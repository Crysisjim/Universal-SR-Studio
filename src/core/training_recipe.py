"""Build and validate the assistant's three-stage training recipe."""
from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path

from src.core import engine_paths
from src.core.config_handler import ConfigHandler, format_config_document, read_config_document
from src.core.otf_custom_degradations import _ALL_CUSTOM_KEYS
from src.core.otf_fixed import FIXED_OTF_KEY
from src.core.wizard_advanced import _t


DEFAULT_ITERATIONS = (200_000, 100_000, 50_000)
_STAGE_SUFFIX = "_recipe_S"
_STAGE_NAME = re.compile(r"(.+)_recipe_S([123])$", re.IGNORECASE)

# Values are inputs to ConfigHandler, which maps them to each engine's options.
_OTF_PROFILES = (
    dict(blur_prob=0.15, blur_sigma=[0.2, 0.6], second_blur_prob=0.0, blur_sigma2=[0.2, 0.4],
         resize_prob=[0, 0, 1], resize_range=[1, 1], resize_prob2=[0, 0, 1], resize_range2=[1, 1],
         gaussian_noise_prob=0.5, noise_range=[0, 2], poisson_scale_range=[0, 0.1],
         gaussian_noise_prob2=0.5, noise_range2=[0, 1], poisson_scale_range2=[0, 0.05],
         jpeg_prob=0.25, jpeg_range=[92, 100], jpeg_prob2=0.15, jpeg_range2=[95, 100],
         sinc_prob=0.0, sinc_prob2=0.0, final_sinc_prob=0.0),
    dict(blur_prob=0.45, blur_sigma=[0.2, 1.5], second_blur_prob=0.35, blur_sigma2=[0.2, 1],
         resize_prob=[0.1, 0.35, 0.55], resize_range=[0.7, 1.2],
         resize_prob2=[0.1, 0.25, 0.65], resize_range2=[0.8, 1.15],
         gaussian_noise_prob=0.55, noise_range=[0, 10], poisson_scale_range=[0.05, 0.5],
         gaussian_noise_prob2=0.55, noise_range2=[0, 6], poisson_scale_range2=[0.05, 0.3],
         jpeg_prob=0.65, jpeg_range=[65, 98], jpeg_prob2=0.45, jpeg_range2=[70, 98],
         sinc_prob=0.1, sinc_prob2=0.1, final_sinc_prob=0.25),
    dict(blur_prob=0.7, blur_sigma=[0.2, 2.5], second_blur_prob=0.55, blur_sigma2=[0.2, 1.8],
         resize_prob=[0.2, 0.55, 0.25], resize_range=[0.5, 1.5],
         resize_prob2=[0.2, 0.45, 0.35], resize_range2=[0.65, 1.3],
         gaussian_noise_prob=0.6, noise_range=[0, 18], poisson_scale_range=[0.05, 1],
         gaussian_noise_prob2=0.6, noise_range2=[0, 12], poisson_scale_range2=[0.05, 0.7],
         jpeg_prob=0.9, jpeg_range=[40, 95], jpeg_prob2=0.75, jpeg_range2=[45, 95],
         sinc_prob=0.15, sinc_prob2=0.15, final_sinc_prob=0.5),
)


def _engine_root(redux):
    return Path(engine_paths.redux_path() if redux else engine_paths.neosr_path()).absolute()


def _engine_path(path, redux):
    path = Path(os.path.expanduser(path))
    return Path(os.path.abspath(_engine_root(redux) / path))


def _path_key(path):
    return os.path.normcase(os.path.normpath(path))


def _run_path(config, redux):
    root = _engine_root(redux) / "experiments"
    if not redux:
        custom = (config.get("path") or {}).get("experiments_root")
        if custom:
            root = Path(os.path.abspath(_engine_root(redux) / custom))
    return root / config["name"]


def final_model_path(config, *, redux):
    """Return the generator saved at normal completion by the target engine."""
    if redux:
        ema = float((config.get("train") or {}).get("ema_decay", 0) or 0) > 0
        extension = (config.get("logger") or {}).get("save_checkpoint_format", "safetensors")
        filename = f"net_g{'_ema' if ema else ''}_latest.{extension}"
    else:
        filename = "net_g_latest.pth"
    return _run_path(config, redux) / "models" / filename


def recipe_dataset_mode(base, *, redux):
    """Check the base config and return the input mode understood by the recipe."""
    if isinstance(base, dict):
        network = base.get("network_g")
        datasets = base.get("datasets") or {}
        train = datasets.get("train") if isinstance(datasets, dict) else None
        if (isinstance(network, dict) and network.get("type") and isinstance(train, dict)
                and train.get("dataroot_gt") and isinstance(base.get("train"), dict)):
            dataset_type = str(train.get("type", "")).lower()
            if dataset_type == ("realesrgandataset" if redux else "otf"):
                return "otf"
            if dataset_type == ("pairedimagedataset" if redux else "paired"):
                return "paired"
    raise ValueError(_t(
        "Choisis une configuration d’entraînement image OTF ou appariée avec une architecture et un dossier HR.",
        "Choose an OTF or paired image training config with a generator architecture and an HR folder.",
    ))


def build_recipe(base, *, redux, name, iterations=DEFAULT_ITERATIONS, paired_lq=()):
    """Return three independent native option documents in training order."""
    mode = recipe_dataset_mode(base, redux=redux)
    if not name.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError(_t("Nom d’expérience incomplet ou invalide.", "Missing or invalid experiment name."))
    if len(iterations) != 3 or any(type(count) is not int or count < 1 for count in iterations):
        raise ValueError(_t("Indique trois nombres d’itérations positifs.", "Enter three positive iteration counts."))

    if mode == "paired":
        dataset = base["datasets"]["train"]
        gt = dataset["dataroot_gt"]
        root_count = len(gt) if redux and isinstance(gt, list) else 1
        lq_stages = [
            [roots] if isinstance(roots, str) else list(roots or ())
            for roots in (dataset.get("dataroot_lq"), *paired_lq)
        ]
        lq_paths = [path for roots in lq_stages for path in roots]
        if (len(lq_stages) != 3 or any(len(roots) != root_count for roots in lq_stages)
                or any(not isinstance(path, str) or not path.strip() for path in lq_paths)
                or len({_path_key(_engine_path(path, redux)) for path in lq_paths}) != len(lq_paths)):
            raise ValueError(_t(
                f"Indique {root_count} dossier(s) LQ par étape, dans l’ordre des dossiers HR, avec des chemins distincts.",
                f"Specify {root_count} LQ folder(s) per stage, in the order of the HR folders, with distinct paths.",
            ))

    handler = ConfigHandler()
    handler.set_engine("TraiNNer-Redux" if redux else "NeoSR")
    stages = []
    for index, count in enumerate(iterations):
        gan = index == 2
        config = deepcopy(base)
        config["name"] = f"{name.strip()}{_STAGE_SUFFIX}{index + 1}"
        options = dict(
            total_iter=count, dataset_mode=mode, loss_pixel=True,
            pixel_criterion="l1loss" if redux else "L1Loss",
            loss_mssim=index > 0, weight_loss_mssim=0.5,
            loss_percep=index > 0, weight_loss_percep=0.02,
            use_gan=gan, net_d_type="dunet", dyn_gan_weight=0.1,
            lr_d=1e-4, optim_g="AdamW",
        )
        if mode == "otf":
            options.update(deepcopy(_OTF_PROFILES[index]))
        generated = handler.build_config(options)
        train = config["train"]
        for key in list(train):
            if (key.endswith(("_opt", "_opt2")) or key.startswith(("gan_", "eco_"))
                    or key in ("optim_d", "optim_d2", "eco", "adaptive_d", "wavelet_guided", "losses")):
                del train[key]
        for key in ("network_d", "network_d2", "network_g_teacher", "network_ae",
                    "loss_phase2", "loss_phase2_ramp", "deg_phase2", "deg_phase2_ramp", FIXED_OTF_KEY):
            config.pop(key, None)
        for key, value in generated["train"].items():
            if key.endswith("_opt") or key in ("losses", "optim_d"):
                train[key] = value
        train["total_iter"] = count
        if not redux or "n_iter" in train:
            train["n_iter"] = count
        logger = config.get("logger") or {}
        config["logger"] = logger
        if not redux or "total_iter" in logger:
            logger["total_iter"] = count
        if "total_iter" in config:
            config["total_iter"] = count
        # Refresh iteration-dependent scheduler defaults while preserving its type/options.
        scheduler = train.get("scheduler") or {}
        sched_type = str(scheduler.get("type", "")).lower()
        if sched_type == "multisteplr":
            milestones = [count * i // 4 for i in (1, 2, 3)]
            scheduler["milestones"] = sorted(set(milestones) - {0})
        elif sched_type == "cosineannealinglr":
            scheduler["T_max"] = count
        elif "total_iters" in scheduler:
            scheduler["total_iters"] = count
        if gan:
            config["network_d"] = generated["network_d"]
            train.setdefault("optim_g", generated["train"]["optim_g"])["lr"] = 1e-4
        if mode == "otf":
            _apply_otf(config, generated, _OTF_PROFILES[index], redux)
        elif index:
            lq = lq_stages[index]
            config["datasets"]["train"]["dataroot_lq"] = lq if redux else lq[0]
        paths = config.get("path") or {}
        config["path"] = paths
        for key in ("resume_state", "pretrain_network_d", "pretrain_network_d2",
                    "pretrain_network_g_teacher", "eco_pretrain_g", "ignore_resume_networks"):
            paths.pop(key, None)
        if index:
            paths["pretrain_network_g"] = final_model_path(stages[-1], redux=redux).as_posix()
            paths["strict_load_g"] = True
            if redux:
                paths["param_key_g"] = None
            else:
                paths.pop("param_key_g", None)
        elif not paths.get("pretrain_network_g"):
            paths.pop("pretrain_network_g", None)
        stages.append(config)
    return stages


def _apply_otf(config, generated, profile, redux):
    train = config["datasets"]["train"]
    if redux:
        config["high_order_degradation"] = True
        config.update(lq_usm=False, thicklines_prob=0.0)
        for key in _ALL_CUSTOM_KEYS:
            config.pop(key, None)
        # The recipe owns these draws as well as the scalar probabilities and ranges.
        for suffix in ("", "2", "3"):
            for field in ("resize_mode_list", "resize_mode_prob"):
                key = field + suffix
                config[key] = generated[key]
        kernels = generated["datasets"]["train"]
        for suffix in ("", "2"):
            for field in ("kernel_list", "kernel_prob", "kernel_range", "betag_range", "betap_range"):
                key = field + suffix
                train[key] = kernels[key]
        train["final_kernel_range"] = kernels["final_kernel_range"]
        for key in profile:
            engine_key = "blur_prob2" if key == "second_blur_prob" else key
            if engine_key in generated["datasets"]["train"]:
                train[engine_key] = generated["datasets"]["train"][engine_key]
            else:
                config[engine_key] = generated[engine_key]
    else:
        config["model_type"] = "otf"
        degradations = config.setdefault("degradations", {})
        for key in _ALL_CUSTOM_KEYS:
            degradations.pop(key, None)
            train.pop(key, None)
        # NeoSR overlays [degradations] onto [datasets.train] at startup.
        neo_options = generated["degradations"]
        degradations.update({key: neo_options[key] for key in profile if key in neo_options})
        for suffix in ("", "2"):
            for field in ("kernel_list", "kernel_prob", "betag_range", "betap_range"):
                key = field + suffix
                degradations[key] = neo_options[key]
        for key in ("blur_prob", "jpeg_prob2", "resize_mode_list", "resize_mode_prob",
                    "resize_mode_list2", "resize_mode_prob2", "resize_mode_list3", "resize_mode_prob3"):
            degradations.pop(key, None)


def save_recipe(stages, folder, *, redux):
    """Write all options before the caller adds anything to the queue."""
    extension = ".yml" if redux else ".toml"
    paths = [Path(folder).absolute() / (stage["name"] + extension) for stage in stages]
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(_t(f"Ce fichier existe déjà : {path}", f"This file already exists: {path}"))
    texts = [format_config_document(stage, redux=redux) for stage in stages]
    for path, content in zip(paths, texts):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return paths


def check_queue_chains(paths):
    """Return (localized warnings, consumer index -> (producer index, weight path))."""
    configs, groups, outputs = {}, {}, {}
    warnings, dependencies = [], {}
    for index, path in enumerate(paths):
        redux = Path(path).suffix.lower() in (".yml", ".yaml")
        try:
            config = read_config_document(path)
            name = config["name"]
            stage = _STAGE_NAME.fullmatch(name)
            output = final_model_path(config, redux=redux)
            pretrain = (config.get("path") or {}).get("pretrain_network_g")
            pretrain = _engine_path(pretrain, redux) if pretrain else None
        except Exception:
            if _STAGE_NAME.fullmatch(Path(path).stem):
                warnings.append(_t(f"Configuration de recette illisible : {path}",
                                   f"Cannot read recipe config: {path}"))
            continue
        configs[index] = (config, redux, output, pretrain)
        outputs.setdefault(_path_key(output), []).append(index)
        if stage:
            prefix, number = stage.groups()
            groups.setdefault((redux, prefix.casefold()), {}).setdefault(int(number), []).append(index)

    for index, (config, redux, _, pretrain) in configs.items():
        name = config["name"]
        stage = _STAGE_NAME.fullmatch(name)
        producers = outputs.get(_path_key(pretrain), []) if pretrain else []
        if stage:
            prefix, number = stage.groups()
            number = int(number)
            group = groups[redux, prefix.casefold()]
            if len(group[number]) > 1:
                if group[number][0] == index:
                    warnings.append(_t(f"{name} apparaît plusieurs fois dans la file.",
                                       f"{name} appears more than once in the queue."))
                continue
            if number > 1:
                previous = f"S{number - 1}"
                earlier = group.get(number - 1, [])
                if len(earlier) != 1 or earlier[0] >= index:
                    warnings.append(_t(f"{name} doit être précédé de son étape {previous} dans la file.",
                                       f"{name} must have its {previous} stage earlier in the queue."))
                    continue
                source, _, expected, _ = configs[earlier[0]]
                if earlier[0] not in producers:
                    warnings.append(_t(f"{name} doit charger le modèle final de {previous} : {expected}",
                                       f"{name} must load the final model from {previous}: {expected}"))
                    continue
                if any(config.get(key) != source.get(key) for key in ("network_g", "scale")):
                    warnings.append(_t(
                        f"{name} doit utiliser le même générateur et la même échelle que {previous}.",
                        f"{name} must use the same generator and scale as {previous}.",
                    ))
                    continue
        if len(producers) > 1:
            warnings.append(_t(f"{name} référence un modèle produit par plusieurs éléments : {pretrain}",
                               f"{name} references a model produced by multiple queue items: {pretrain}"))
        elif producers:
            producer = producers[0]
            if producer >= index:
                producer_name = configs[producer][0]["name"]
                warnings.append(_t(f"{name} doit être placé après {producer_name} pour charger son modèle.",
                                   f"{name} must be placed after {producer_name} to load its model."))
            else:
                dependencies[index] = producer, pretrain
    return warnings, dependencies
