"""CPU validation of two same-iteration generators through Spandrel."""
from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

# Also launched directly by the engine Python in portable builds.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.dataset_tools import DatasetTools
from src.core.image_io import resize_float
from src.core.image_metrics import load01, psnr, ssim
from src.core.translations import script_tr as tr


EVENT_PREFIX = "USRS_COMPARE "


def checkpoint_pairs(experiment):
    """Return iterations with both weights, preferring PTH when both formats exist."""
    if not experiment:
        return {}
    folder = Path(experiment).resolve()
    if (folder / "models").is_dir():
        folder = folder / "models"
    elif folder.name.casefold() == "resume_models":
        folder = folder.parent
    if not folder.is_dir():
        return {}
    by_variant = ({}, {})
    pattern = re.compile(r"net_g(_ema)?_(\d+)\.(pth|safetensors)", re.IGNORECASE)
    # traiNNer-Redux publishes EMA weights in models and keeps net_g in resume_models.
    for directory in (folder, folder / "resume_models"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            match = pattern.fullmatch(path.name)
            if match and path.is_file():
                slots = by_variant[bool(match[1])]
                iteration = int(match[2])
                previous = slots.get(iteration)
                if previous is None or (path.suffix.lower() == ".pth" and previous.suffix.lower() != ".pth"):
                    slots[iteration] = path
    regular, ema = by_variant
    return {i: (regular[i], ema[i]) for i in sorted(regular.keys() & ema.keys(), reverse=True)}


def _models(paths, t=tr):
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    try:
        import spandrel_extra_arches
        spandrel_extra_arches.install(ignore_duplicates=True)
    except ImportError:
        pass
    loader = ModelLoader(device="cpu")
    models = []
    for i, path in enumerate(paths):
        try:
            if Path(path).suffix.lower() == ".pth":
                weights = torch.load(path, map_location="cpu", weights_only=True)
                ema_keys = ("params_ema", "params-ema")
                keys = ema_keys if i else ("params_g", "params", "model_state_dict", "state_dict", "model", "net")
                for key in keys:
                    if isinstance(weights.get(key), dict):
                        weights = weights[key]
                        break
                else:
                    if i == 0 and any(isinstance(weights.get(key), dict) for key in ema_keys):
                        raise ValueError(t("Poids sans EMA absents", "Non-EMA weights missing"))
                model = loader.load_from_state_dict(weights)
            else:
                model = loader.load_from_file(path)
        except Exception as e:
            raise RuntimeError(f"{path}: {type(e).__name__} {e}") from e
        if not isinstance(model, ImageModelDescriptor) or (model.input_channels, model.output_channels) != (3, 3):
            raise ValueError(t(f"{path}: modèle image RGB requis", f"{path}: RGB image model required"))
        models.append(model.float().eval())
    if models[0].scale != models[1].scale:
        raise ValueError(t("Échelles des modèles différentes", "Models have different scales"))
    return models


def _preview(array):
    import numpy as np
    from PIL import Image

    image = Image.fromarray(np.rint(array * 255).astype(np.uint8))
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def compare(paths, gt, lq, emit, preview_stem=None, language="fr"):
    """Score the same valid images for both models or regenerate one visual pair."""
    import numpy as np
    import torch

    def t(fr, en):
        return en if language == "en" else fr

    models = _models(paths, t)
    scale = models[0].scale
    tools = DatasetTools()
    if lq:
        rows = tools.match_pairs(gt, lq, lambda msg: emit("note", text=msg), t)
    else:
        duplicates = set()
        files = tools._list_images(gt, ambiguous=duplicates)
        for stem in sorted(duplicates):
            emit("skip", stem=stem, reason=t("Nom ambigu", "Ambiguous name"))
        rows = [(s, files[s], None) for s in sorted(files.keys() - duplicates)]

    count, mse_sums, ssim_sums = 0, [0., 0.], [0., 0.]
    for stem, gt_path, lq_path in rows:
        if preview_stem is not None and stem != preview_stem:
            continue
        try:
            target = load01(gt_path)
            h, w = target.shape[:2]
            if lq_path is None:
                h, w = h // scale * scale, w // scale * scale
                if not h or not w:
                    raise ValueError(t("Image trop petite", "Image too small"))
                target = target[:h, :w]
                source = np.clip(resize_float(target, (w // scale, h // scale)), 0., 1.)
            else:
                source = load01(lq_path)
                if (source.shape[0] * scale, source.shape[1] * scale) != (h, w):
                    raise ValueError(f"GT {w}×{h}, LQ {source.shape[1]}×{source.shape[0]}, ×{scale}")

            x = torch.from_numpy(np.ascontiguousarray(source.transpose(2, 0, 1))).unsqueeze(0)
            outputs = [m(x)[0].permute(1, 2, 0).numpy() for m in models]
            if any(out.shape != target.shape or not np.isfinite(out).all() for out in outputs):
                raise ValueError(t("Sortie invalide", "Invalid model output"))
            if preview_stem is not None:
                emit("preview", stem=stem, images=[_preview(out) for out in outputs])
                return
            values = [(psnr(target, out), ssim(target, out)) for out in outputs]
            for i, (p, s) in enumerate(values):
                mse_sums[i] += float(np.mean((target - outputs[i]) ** 2))
                ssim_sums[i] += s
            count += 1
            emit("image", stem=stem, values=values)
        except Exception as e:
            if preview_stem is not None:
                raise
            emit("skip", stem=stem, reason=str(e))
    if not count:
        raise ValueError(t("Aucune paire valide", "No valid pairs"))
    emit("summary", count=count, values=[
        (float(-10 * np.log10(m / count)) if m else None, s / count)
        for m, s in zip(mse_sums, ssim_sums)
    ])


def _main():
    def emit(kind, **payload):
        print(EVENT_PREFIX + json.dumps(dict(kind=kind, **payload)), flush=True)

    _, regular, ema, gt, lq, lang, *preview = sys.argv
    try:
        compare((regular, ema), gt, lq, emit, preview[0] if preview else None, lang)
    except Exception as e:
        emit("error", text=f"{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
