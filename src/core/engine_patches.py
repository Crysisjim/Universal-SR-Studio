"""Small, targeted patches to UPSTREAM traiNNer-redux/neosr engine files.

Distinct from custom_archs/custom_engine/custom_neosr_archs (whole NEW files the
official engine doesn't ship — pure additions, safe to just copy in). These are
real bugs found in files the official engine DOES ship — a plain `git pull` or a
fresh re-clone of the engine silently reverts them, because there's nothing in the
official repo tracking our fix. Without this module, each fix only lives in
whoever's session memory found it, which is exactly how we lost track of them once
already (see Changelog Dev, 2026-09-03 incident: USRS-EXPERIMENTAL deleted by a
runaway agent, fixes had to be reapplied from memory on re-clone).

Registered patches are applied automatically and idempotently, right alongside the
custom-file injection, at every training start (runner.py::_inject_custom_engine_files)
and before every Quick Upscale run (quick_upscale.py::ensure_custom_archs) — so they
self-heal across engine re-clones/updates instead of silently disappearing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

# Core module (also imported outside the Qt app): language from USRS_UI_LANG,
# which qt_ui.i18n sets for the whole process.
from src.core.translations import script_tr as tr


def _desc(patch: dict, idx: int) -> str:
    """Patch description in one language: (fr, en) tuple or a plain English string."""
    d = patch.get("description", "")
    return d[idx] if isinstance(d, tuple) else d

# Each patch: engine ("redux" or "neosr"), path (relative to that engine's own root
# folder — traiNNer-redux/ or neosr/ — NOT the traiNNer/ or neosr/ subfolder), the
# exact old/new text (matched literally, once), and a short description for logs.
ENGINE_PATCHES: list[dict] = [
    {
        "engine": "neosr",
        "path": "neosr/archs/krgn_arch.py",
        "old": (
            '        std = torch.Tensor(rgb_std).to("cuda")\n'
            '        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1).to(\n'
            '            "cuda"\n'
            '        )\n'
            '        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean).to("cuda")\n'
        ),
        "new": (
            '        std = torch.tensor(rgb_std, dtype=torch.float32)\n'
            '        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)\n'
            '        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean, dtype=torch.float32)\n'
        ),
        "description": (
            ("KRGN MeanShift : harmonise les périphériques des tenseurs.",
            'KRGN MeanShift hardcoded .to("cuda") on tensors while torch.eye(3) is '
            "never moved -> RuntimeError: two devices, cuda:0 and cpu, at every "
            "construction (even on a CUDA machine). Let the module's own .to(device) "
            "call (done by the training/inference framework) handle placement.")
        ),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/base_model.py",
        "old": (
            '        for i, scheduler in enumerate(self.schedulers):\n'
            '            if not self.optimizers_skipped[i]:\n'
            '                scheduler.step()\n'
        ),
        "new": (
            '        for i, scheduler in enumerate(self.schedulers):\n'
            '            if not self.optimizers_skipped[i]:\n'
            '                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):\n'
            '                    # ReduceLROnPlateau.step() requires a metric argument, unlike\n'
            '                    # every other LRScheduler subclass which takes none. Feed it\n'
            '                    # the running total training loss (falls back to a no-op-safe\n'
            '                    # value if unavailable this early) so plateau scheduling\n'
            '                    # doesn\'t crash with:\n'
            '                    # TypeError: step() missing 1 required positional argument: \'metrics\'\n'
            '                    metric = self.log_dict.get("l_g_total")\n'
            '                    if metric is None:\n'
            '                        metric = self.log_dict.get("l_total")\n'
            '                    if metric is not None:\n'
            '                        scheduler.step(metric)\n'
            '                else:\n'
            '                    scheduler.step()\n'
        ),
        "description": (
            ("ReduceLROnPlateau : transmet la perte d’entraînement au scheduler.",
            "base_model.py::update_learning_rate called scheduler.step() generically for "
            "all scheduler types -> TypeError: step() missing 1 required positional "
            "argument: 'metrics' when using REDUCELRONPLATEAU. Branch and pass the "
            "running training loss as the metric for ReduceLROnPlateau.")
        ),
    },
    {
        "engine": "neosr",
        "path": "neosr/models/base.py",
        "old": (
            '        elif optim_type in {"SOAP_SF", "soap_sf"}:\n'
            '            optimizer = soap_sf(params, lr, **kwargs)\n'
            '        else:\n'
            '            logger = get_root_logger()\n'
            '            msg = f"{tc.red}Optimizer {optim_type} is not supported yet.{tc.end}"\n'
            '            logger.error(msg)\n'
            '            sys.exit(1)\n'
            '\n'
            '        return cast("Optimizer", optimizer)\n'
        ),
        "new": (
            '        elif optim_type in {"SOAP_SF", "soap_sf"}:\n'
            '            optimizer = soap_sf(params, lr, **kwargs)\n'
            '        else:\n'
            '            # Accept "standalone" schedule-free optimizer names too, i.e. the\n'
            '            # naming convention used by the `schedulefree` PyPI package itself\n'
            '            # (AdamWScheduleFree, AdanScheduleFree, SOAPScheduleFree, ...)\n'
            '            # rather than only our own `_SF`-suffixed names. Normalize by\n'
            '            # stripping separators/case so "AdamWScheduleFree",\n'
            '            # "adamw_schedule_free" and "AdamW_SF" all resolve to the same\n'
            '            # bundled implementation instead of hitting the\n'
            '            # "not supported yet" -> sys.exit(1) fallback below.\n'
            '            normalized = optim_type.lower().replace("_", "").replace("-", "")\n'
            '            sf_alias_map = {\n'
            '                "adamwschedulefree": adamw_sf,\n'
            '                "adamschedulefree": adamw_sf,\n'
            '                "adanschedulefree": adan_sf,\n'
            '                "soapschedulefree": soap_sf,\n'
            '            }\n'
            '            if normalized.endswith("schedulefree") and normalized in sf_alias_map:\n'
            '                optimizer = sf_alias_map[normalized](params, lr, **kwargs)\n'
            '            else:\n'
            '                logger = get_root_logger()\n'
            '                msg = f"{tc.red}Optimizer {optim_type} is not supported yet.{tc.end}"\n'
            '                logger.error(msg)\n'
            '                sys.exit(1)\n'
            '\n'
            '        return cast("Optimizer", optimizer)\n'
        ),
        "description": (
            ("Optimiseurs à taux sans scheduler : reconnaît les noms du paquet.",
            "base.py::get_optimizer only mapped our own _SF-suffixed names -> "
            "standalone schedule_free optimizer names (AdamWScheduleFree, etc., the "
            "`schedulefree` package's own naming convention) hit the unsupported-optimizer "
            "sys.exit(1) fallback. Normalize and alias them onto the bundled _SF impls.")
        ),
    },
    {
        "engine": "redux",
        "path": "traiNNer/losses/ldl_loss.py",
        "old": (
            '        elif self.criterion_type == "charbonnier":\n'
            '            self.criterion = charbonnier_loss\n'
        ),
        "new": (
            '        elif self.criterion_type == "charbonnier":\n'
            '            self.criterion = charbonnier_loss\n'
            '        elif self.criterion_type == "huber":\n'
            '            self.criterion = torch.nn.HuberLoss()\n'
            '        else:\n'
            '            raise ValueError(\n'
            '                f"LDLLoss: unsupported criterion \'{criterion}\'. "\n'
            '                "Use \'l1\', \'l2\', \'charbonnier\', or \'huber\'."\n'
            '            )\n'
        ),
        "description": (
            ("LDL : ajoute le critère Huber.",
            "LDLLoss only supports l1/l2/charbonnier criteria upstream -> "
            "self.criterion is never assigned when criterion='huber' (a criterion "
            "the app UI offers for LDL loss) -> AttributeError at forward() time. "
            "Add a HuberLoss branch (migrated from the older ad-hoc "
            "runner.py::_patch_ldl_loss_huber patcher into this registry).")
        ),
    },
    # --- 2-discriminator support (network_d2/gan_opt2/optim_d2) ---
    {
        "engine": "redux",
        "path": 'traiNNer/utils/redux_options.py',
        "old": '    pretrain_network_d: Annotated[\n        str | None,\n        Meta(\n            description="Path to the pretrain model for the discriminator. `pth` and `safetensors` formats are supported."\n        ),\n    ] = None\n    param_key_d: str | None = None\n    strict_load_d: Annotated[\n        bool,\n        Meta(\n            description="Whether to load the pretrain model for the discriminator in strict mode. It should be enabled in most cases."\n        ),\n    ] = True\n',
        "new": '    pretrain_network_d: Annotated[\n        str | None,\n        Meta(\n            description="Path to the pretrain model for the discriminator. `pth` and `safetensors` formats are supported."\n        ),\n    ] = None\n    param_key_d: str | None = None\n    strict_load_d: Annotated[\n        bool,\n        Meta(\n            description="Whether to load the pretrain model for the discriminator in strict mode. It should be enabled in most cases."\n        ),\n    ] = True\n    pretrain_network_d2: Annotated[\n        str | None,\n        Meta(\n            description="Path to the pretrain model for the optional second discriminator (network_d2). `pth` and `safetensors` formats are supported."\n        ),\n    ] = None\n    param_key_d2: str | None = None\n    strict_load_d2: Annotated[\n        bool,\n        Meta(\n            description="Whether to load the pretrain model for the second discriminator in strict mode. It should be enabled in most cases."\n        ),\n    ] = True\n',
        "description": (
            ("Deux discriminateurs : options de chargement du modèle D2.", "2-discriminator support: PathOptions needs pretrain_network_d2/param_key_d2/strict_load_d2 for the optional second discriminator's pretrained-weight loading.")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/utils/redux_options.py',
        "old": '    adaptive_d_ema_decay: float = 0.999\n    adaptive_d_threshold: float = 1.02\n',
        "new": '    adaptive_d_ema_decay: float = 0.999\n    adaptive_d_threshold: float = 1.02\n    # Design note (2-discriminator support): when network_d2 is also defined,\n    # adaptive_d applies independently to each discriminator (its own EMA of\n    # l_g_gan / l_g_gan2 and its own pause decision). This is a more correct\n    # design in theory -- it lets D1 pause while D2 keeps training if only D1\n    # is dominating -- but it has NOT been empirically validated against the\n    # simpler "pause both together" alternative; no A/B training run was done\n    # as part of this change. Treat it as a reasonable default, not a proven\n    # improvement.\n',
        "description": (
            ("Deux discriminateurs : documente le comportement adaptatif de D2.", '2-discriminator support: document the independent-per-discriminator adaptive_d design choice (not empirically validated vs a shared-pause alternative).')
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/utils/redux_options.py',
        "old": '    optim_d: Annotated[\n        dict[str, Any] | None,\n        Meta(description="The optimizer to use for the discriminator model."),\n    ] = None\n',
        "new": '    optim_d: Annotated[\n        dict[str, Any] | None,\n        Meta(description="The optimizer to use for the discriminator model."),\n    ] = None\n    optim_d2: Annotated[\n        dict[str, Any] | None,\n        Meta(\n            description="The optimizer to use for the optional second discriminator (network_d2). Can use a different type/lr than optim_d."\n        ),\n    ] = None\n',
        "description": (
            ("Deux discriminateurs : configuration de l’optimiseur de D2.", "2-discriminator support: TrainOptions.optim_d2, the second discriminator's own optimizer config (can differ from optim_d, e.g. different LR).")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/utils/redux_options.py',
        "old": '    gan_opt: dict[str, Any] | None = None\n',
        "new": '    gan_opt: dict[str, Any] | None = None\n    gan_opt2: Annotated[\n        dict[str, Any] | None,\n        Meta(\n            description="GAN loss options for the optional second discriminator (network_d2). Has its own loss_weight, applied to l_g_gan2 (the generator loss vs net_d2), independent of gan_opt\'s weight for the first discriminator. Only used when network_d2 is defined."\n        ),\n    ] = None\n',
        "description": (
            ("Deux discriminateurs : configuration de la perte GAN de D2.", "2-discriminator support: TrainOptions.gan_opt2, the second discriminator's GAN loss (own loss_weight -> relative D1/D2 weighting is just the ratio of gan_opt.loss_weight / gan_opt2.loss_weight, no separate combination-weight field needed).")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/utils/redux_options.py',
        "old": '    network_d: Annotated[\n        dict[str, Any] | None,\n        Meta(description="The options for the discriminator model."),\n    ] = None\n',
        "new": '    network_d: Annotated[\n        dict[str, Any] | None,\n        Meta(description="The options for the discriminator model."),\n    ] = None\n    network_d2: Annotated[\n        dict[str, Any] | None,\n        Meta(\n            description="The options for an optional second discriminator, trained simultaneously alongside network_d with its own loss (gan_opt2) and optimizer (optim_d2). Requires network_d to also be defined. Useful for combining discriminators from complementary domains (e.g. a spatial discriminator + a spectral discriminator, as recommended by the DualFormer paper) rather than using a single discriminator."\n        ),\n    ] = None\n',
        "description": (
            ("Deux discriminateurs : configuration de l’architecture de D2.", "2-discriminator support: ReduxOptions.network_d2, the optional second discriminator's architecture config.")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/base_model.py',
        "old": '        self.l_g_gan_ema = torch.tensor(0.0, device=self.device)\n        self.adaptive_d = False\n',
        "new": '        self.l_g_gan_ema = torch.tensor(0.0, device=self.device)\n        self.l_g_gan_ema2 = torch.tensor(0.0, device=self.device)\n        self.adaptive_d = False\n',
        "description": (
            ("Deux discriminateurs : moyenne mobile de la perte GAN de D2.", "2-discriminator support: BaseModel needs a default l_g_gan_ema2 (second discriminator's own adaptive-D EMA) alongside l_g_gan_ema.")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/base_model.py',
        "old": '        self.net_d = None\n        self.net_ae = None\n',
        "new": '        self.net_d = None\n        self.net_d2 = None\n        self.net_ae = None\n',
        "description": (
            ("Deux discriminateurs : initialise le second discriminateur.", '2-discriminator support: BaseModel needs a default net_d2 = None alongside net_d.')
        ),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                    self.net_d = self.model_to_device(self.net_d)\n'
            '\n'
            '            self.losses = {}\n'
            '\n'
            '            self.ema_decay = 0\n'
            '            self.net_g_ema: EMA | None = None\n'
            '\n'
            '            self.optimizer_g: Optimizer | None = None\n'
            '            self.optimizer_d: Optimizer | None = None\n'
            '\n'
            '            self.init_training_settings()\n'
        ),
        "new": (
            '                    self.net_d = self.model_to_device(self.net_d)\n'
            '\n'
            '            # Optional second discriminator (network_d2). Generic 2-discriminator\n'
            '            # support: any pair among the registered discriminators can be trained\n'
            '            # simultaneously, each with its own loss (gan_opt2) and optimizer\n'
            '            # (optim_d2), combined into the generator loss as a weighted sum (each\n'
            '            # discriminator keeps its own gan_opt(.2).loss_weight, so the "relative\n'
            '            # weight" between D1 and D2 is just the ratio of those two existing\n'
            '            # fields -- no separate combination-weight field was needed).\n'
            '            self.has_gan2 = False\n'
            '            gan_opt2 = self.opt.train.gan_opt2\n'
            '            if gan_opt2 and gan_opt2.get("loss_weight", 0) != 0:\n'
            '                self.has_gan2 = True\n'
            '\n'
            '            self.net_d2 = None\n'
            '            if self.has_gan2:\n'
            '                if self.opt.network_d is None:\n'
            '                    raise ValueError(\n'
            '                        "network_d2 requires network_d to also be defined (network_d2 is a *second*, additional discriminator)."\n'
            '                    )\n'
            '                if self.opt.train.optim_d2 is None:\n'
            '                    raise ValueError(\n'
            '                        "GAN loss for the second discriminator requires optim_d2. Define optim_d2 or disable gan_opt2."\n'
            '                    )\n'
            '                if self.opt.network_d2 is None:\n'
            '                    raise ValueError(\n'
            '                        "gan_opt2 requires discriminator network (network_d2). Define network_d2 or disable gan_opt2."\n'
            '                    )\n'
            '                else:\n'
            '                    self.net_d2 = build_network(self.opt.network_d2)\n'
            '                    if self.opt.path.pretrain_network_d2 is not None:\n'
            '                        self.load_network(\n'
            '                            self.net_d2,\n'
            '                            self.opt.path.pretrain_network_d2,\n'
            '                            self.opt.path.strict_load_d2,\n'
            '                            self.opt.path.param_key_d2,\n'
            '                        )\n'
            '                    self.net_d2 = self.model_to_device(self.net_d2)\n'
            '\n'
            '            self.losses = {}\n'
            '\n'
            '            self.ema_decay = 0\n'
            '            self.net_g_ema: EMA | None = None\n'
            '\n'
            '            self.optimizer_g: Optimizer | None = None\n'
            '            self.optimizer_d: Optimizer | None = None\n'
            '            self.optimizer_d2: Optimizer | None = None\n'
            '\n'
            '            # Independent adaptive-D state for the second discriminator (see\n'
            "            # adaptive_d design note in redux_options.py::TrainOptions). D1's\n"
            '            # self.l_g_gan_ema lives in BaseModel.__init__.\n'
            '            self.l_g_gan_ema2 = torch.tensor(0.0, device=self.device)\n'
            '            self._d_optim_idx: int | None = None\n'
            '            self._d2_optim_idx: int | None = None\n'
            '\n'
            '            self.init_training_settings()\n'
        ),
        "description": ("Deux discriminateurs : construit D2 et initialise son optimiseur.", '2-discriminator support: construct optional net_d2 (mirrors net_d construction/pretrain-load/model_to_device), track its own optimizer slot and adaptive-D EMA state.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '        if self.net_d is not None:\n'
            '            self.net_d.train()\n'
            '\n'
            '        if self.sync_grads_in_step:\n'
        ),
        "new": (
            '        if self.net_d is not None:\n'
            '            self.net_d.train()\n'
            '        if self.net_d2 is not None:\n'
            '            self.net_d2.train()\n'
            '\n'
            '        if self.sync_grads_in_step:\n'
        ),
        "description": ("Deux discriminateurs : met D2 en mode entraînement.", '2-discriminator support: put net_d2 in train() mode.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                    for net in (self.net_g, self.net_d)\n'
            '                    if net is not None\n'
        ),
        "new": (
            '                    for net in (self.net_g, self.net_d, self.net_d2)\n'
            '                    if net is not None\n'
        ),
        "description": ("Deux discriminateurs : synchronise les gradients de D2 sur les GPU.", '2-discriminator support: multi-GPU gradient sync also covers net_d2.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": '        self.scaler_d = make_grad_scaler(self.use_loss_scaling, self.device.type)\n',
        "new": (
            '        self.scaler_d = make_grad_scaler(self.use_loss_scaling, self.device.type)\n'
            '        self.scaler_d2 = make_grad_scaler(self.use_loss_scaling, self.device.type)\n'
        ),
        "description": ("Deux discriminateurs : facteur d’échelle de gradient propre à D2.", '2-discriminator support: own GradScaler for net_d2 (scaler_d2).'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '            if self.net_d is not None:\n'
            '                self.grad_sync.sync_buffers(self.get_bare_model(self.net_d))\n'
        ),
        "new": (
            '            if self.net_d is not None:\n'
            '                self.grad_sync.sync_buffers(self.get_bare_model(self.net_d))\n'
            '            if self.net_d2 is not None:\n'
            '                self.grad_sync.sync_buffers(self.get_bare_model(self.net_d2))\n'
        ),
        "description": ("Deux discriminateurs : synchronise les tampons de D2 sur les GPU.", '2-discriminator support: multi-GPU buffer sync also covers net_d2.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": 'UPDATE_LOG_KEYS = frozenset({"grad_norm_g", "scale_g", "grad_norm_d", "scale_d"})\n',
        "new": (
            'UPDATE_LOG_KEYS = frozenset(\n'
            '    {"grad_norm_g", "scale_g", "grad_norm_d", "scale_d", "grad_norm_d2", "scale_d2"}\n'
            ')\n'
        ),
        "description": ("Deux discriminateurs : journalise grad_norm_d2 et scale_d2.", '2-discriminator support: grad_norm_d2 / scale_d2 logged per update like D1.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": '        assert self.losses, "At least one loss must be defined."\n\n        if not self.has_gan:\n            # warn that discriminator network / optimizer won\'t be used if enabled\n            if self.opt.network_d is not None:\n                logger.warning(\n                    "Discriminator network (network_d) is defined but GAN loss is disabled. Discriminator network will have no effect."\n                )\n\n            if train_opt.optim_d is not None:\n                logger.warning(\n                    "Discriminator optimizer (optim_d) is defined but GAN loss is disabled. Discriminator optimizer will have no effect."\n                )\n',
        "new": '        # gan_opt2 is deliberately NOT part of train_opt.losses (unlike gan_opt):\n        # both discriminators use loss type "ganloss", which would collide under\n        # the same "l_g_gan" label if both went through the generic losses list.\n        # Build it directly here instead, under its own "l_g_gan2" label.\n        if self.has_gan2:\n            assert train_opt.gan_opt2 is not None\n            self.losses["l_g_gan2"] = build_loss(train_opt.gan_opt2).to(\n                self.device,\n                memory_format=self.memory_format,\n                non_blocking=True,\n            )  # pyright: ignore[reportCallIssue]\n\n        assert self.losses, "At least one loss must be defined."\n\n        if not self.has_gan:\n            # warn that discriminator network / optimizer won\'t be used if enabled\n            if self.opt.network_d is not None:\n                logger.warning(\n                    "Discriminator network (network_d) is defined but GAN loss is disabled. Discriminator network will have no effect."\n                )\n\n            if train_opt.optim_d is not None:\n                logger.warning(\n                    "Discriminator optimizer (optim_d) is defined but GAN loss is disabled. Discriminator optimizer will have no effect."\n                )\n\n        if not self.has_gan2:\n            if self.opt.network_d2 is not None:\n                logger.warning(\n                    "Second discriminator network (network_d2) is defined but gan_opt2 is disabled/missing. network_d2 will have no effect."\n                )\n            if train_opt.optim_d2 is not None:\n                logger.warning(\n                    "Second discriminator optimizer (optim_d2) is defined but gan_opt2 is disabled/missing. optim_d2 will have no effect."\n                )\n',
        "description": (
            ("Deux discriminateurs : définit la perte l_g_gan2 de D2.", '2-discriminator support: build the l_g_gan2 loss (own dict entry, kept out of the generic train_opt.losses loop to avoid label collision with l_g_gan) and warn on an unused network_d2/optim_d2, mirroring the existing network_d/optim_d warnings.')
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": '        # optimizer d\n        if self.net_d is not None:\n            assert train_opt.optim_d is not None\n            self.optimizer_d = self.get_optimizer(\n                self.net_d.parameters(), train_opt.optim_d\n            )\n            self.optimizers.append(self.optimizer_d)\n            self.optimizers_skipped.append(False)\n            self.optimizers_schedule_free.append(\n                "SCHEDULEFREE" in train_opt.optim_d["type"].upper()\n            )\n',
        "new": '        # optimizer d\n        if self.net_d is not None:\n            assert train_opt.optim_d is not None\n            self.optimizer_d = self.get_optimizer(\n                self.net_d.parameters(), train_opt.optim_d\n            )\n            self._d_optim_idx = len(self.optimizers)\n            self.optimizers.append(self.optimizer_d)\n            self.optimizers_skipped.append(False)\n            self.optimizers_schedule_free.append(\n                "SCHEDULEFREE" in train_opt.optim_d["type"].upper()\n            )\n\n        # optimizer d2 (optional second discriminator)\n        if self.net_d2 is not None:\n            assert train_opt.optim_d2 is not None\n            self.optimizer_d2 = self.get_optimizer(\n                self.net_d2.parameters(), train_opt.optim_d2\n            )\n            self._d2_optim_idx = len(self.optimizers)\n            self.optimizers.append(self.optimizer_d2)\n            self.optimizers_skipped.append(False)\n            self.optimizers_schedule_free.append(\n                "SCHEDULEFREE" in train_opt.optim_d2["type"].upper()\n            )\n',
        "description": (
            ("Deux discriminateurs : suit les indices des optimiseurs D1 et D2.", "2-discriminator support: track the exact list index each discriminator's optimizer lands at (self._d_optim_idx / self._d2_optim_idx) instead of relying on hardcoded [1]/[-1] indices, which broke once a 3rd optimizer (D2) could be appended after D1.")
        ),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": '        skip_d_update = False\n\n        # optimize net_d\n        if self.net_d is not None:\n            for p in self.net_d.parameters():\n                p.requires_grad = False\n',
        "new": '        skip_d_update = False\n        skip_d2_update = False\n\n        # optimize net_d\n        if self.net_d is not None:\n            for p in self.net_d.parameters():\n                p.requires_grad = False\n        if self.net_d2 is not None:\n            for p in self.net_d2.parameters():\n                p.requires_grad = False\n',
        "description": (
            ("Deux discriminateurs : gèle D2 pendant le calcul du générateur.", "2-discriminator support: freeze net_d2's params during the generator forward pass, same as net_d.")
        ),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                    if label == "l_g_gan":\n'
            '                        assert self.net_d is not None\n'
            '                        fake_g_pred = self.net_d(output)\n'
            '                        l_g_loss = loss(fake_g_pred, True, is_disc=False)\n'
            '\n'
            '                        if self.adaptive_d:\n'
            '                            l_g_gan_ema = (\n'
            '                                self.adaptive_d_ema_decay * self.l_g_gan_ema\n'
            '                                + (1 - self.adaptive_d_ema_decay) * l_g_loss.detach()\n'
            '                            )\n'
            '\n'
            '                            if (\n'
            '                                l_g_gan_ema\n'
            '                                > self.l_g_gan_ema * self.adaptive_d_threshold\n'
            '                            ):\n'
            '                                skip_d_update = True\n'
            '                                self.optimizers_skipped[1] = True\n'
            '                                # print(current_iter, "skip_d_update")\n'
            '\n'
            '                            self.l_g_gan_ema = l_g_gan_ema\n'
            '\n'
            '                    elif label == "l_g_ldl":\n'
        ),
        "new": (
            '                    if label == "l_g_gan":\n'
            '                        assert self.net_d is not None\n'
            '                        fake_g_pred = self.net_d(output)\n'
            '                        l_g_loss = loss(fake_g_pred, True, is_disc=False)\n'
            '\n'
            '                        if self.adaptive_d:\n'
            '                            l_g_gan_ema = (\n'
            '                                self.adaptive_d_ema_decay * self.l_g_gan_ema\n'
            '                                + (1 - self.adaptive_d_ema_decay) * l_g_loss.detach()\n'
            '                            )\n'
            '\n'
            '                            if (\n'
            '                                l_g_gan_ema\n'
            '                                > self.l_g_gan_ema * self.adaptive_d_threshold\n'
            '                            ):\n'
            '                                skip_d_update = True\n'
            '                                assert self._d_optim_idx is not None\n'
            '                                self.optimizers_skipped[self._d_optim_idx] = True\n'
            '                                # print(current_iter, "skip_d_update")\n'
            '\n'
            '                            self.l_g_gan_ema = l_g_gan_ema\n'
            '\n'
            '                    elif label == "l_g_gan2":\n'
            "                        # Second discriminator's generator-facing loss. adaptive_d\n"
            '                        # (when enabled) is independent per discriminator: D1 and D2\n'
            '                        # each keep their own EMA/pause decision.\n'
            '                        assert self.net_d2 is not None\n'
            '                        fake_g_pred2 = self.net_d2(output)\n'
            '                        l_g_loss = loss(fake_g_pred2, True, is_disc=False)\n'
            '\n'
            '                        if self.adaptive_d:\n'
            '                            l_g_gan_ema2 = (\n'
            '                                self.adaptive_d_ema_decay * self.l_g_gan_ema2\n'
            '                                + (1 - self.adaptive_d_ema_decay) * l_g_loss.detach()\n'
            '                            )\n'
            '\n'
            '                            if (\n'
            '                                l_g_gan_ema2\n'
            '                                > self.l_g_gan_ema2 * self.adaptive_d_threshold\n'
            '                            ):\n'
            '                                skip_d2_update = True\n'
            '                                assert self._d2_optim_idx is not None\n'
            '                                self.optimizers_skipped[self._d2_optim_idx] = True\n'
            '\n'
            '                            self.l_g_gan_ema2 = l_g_gan_ema2\n'
            '\n'
            '                    elif label == "l_g_ldl":\n'
        ),
        # the adaptive D warm-start patches below edit this block
        "applied_marker": '                    elif label == "l_g_gan2":\n',
        "description": ("Deux discriminateurs : ajoute la perte de G face à D2.", "2-discriminator support: generator loss vs net_d2 (l_g_gan2) with its own adaptive-D EMA; D1's pause flag uses the tracked self._d_optim_idx."),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                self.scaler_d.step(self.optimizer_d)\n'
            '                update_grad_scaler(self.scaler_d, self.use_loss_scaling)\n'
            '                loss_dict["scale_d"] = grad_scaler_scale(self.scaler_d)\n'
            '                self.optimizer_d.zero_grad(set_to_none=set_to_none)\n'
            '                # adaptive_d may have skipped the previous D update\n'
            '                self.optimizers_skipped[-1] = False\n'
            '\n'
            '        # detached, so the autograd graph of this step is freed now\n'
        ),
        "new": (
            '                self.scaler_d.step(self.optimizer_d)\n'
            '                update_grad_scaler(self.scaler_d, self.use_loss_scaling)\n'
            '                loss_dict["scale_d"] = grad_scaler_scale(self.scaler_d)\n'
            '                self.optimizer_d.zero_grad(set_to_none=set_to_none)\n'
            '                # adaptive_d may have skipped the previous D update\n'
            '                assert self._d_optim_idx is not None\n'
            '                self.optimizers_skipped[self._d_optim_idx] = False\n'
            '\n'
            '        cri_gan2 = self.losses.get("l_g_gan2")\n'
            '\n'
            '        if (\n'
            '            self.net_d2 is not None\n'
            '            and cri_gan2 is not None\n'
            '            and self.optimizer_d2 is not None\n'
            '            and not skip_d2_update\n'
            '        ):\n'
            '            # optimize net_d2 (second discriminator, independent from net_d)\n'
            '            for p in self.net_d2.parameters():\n'
            '                p.requires_grad = True\n'
            '\n'
            '            with torch.autocast(\n'
            '                device_type=self.device.type,\n'
            '                dtype=self.amp_dtype,\n'
            '                enabled=self.use_amp,\n'
            '            ):\n'
            '                real_d2_pred = self.net_d2(real_hr if real_hr is not None else gt)\n'
            '                l_d2_real = cri_gan2(real_d2_pred, True, is_disc=True)\n'
            '                loss_dict["l_d2_real"] = l_d2_real\n'
            '                loss_dict["out_d2_real"] = torch.mean(real_d2_pred.detach())\n'
            '                fake_d2_pred = self.net_d2(output.detach())\n'
            '                l_d2_fake = cri_gan2(fake_d2_pred, False, is_disc=True)\n'
            '                loss_dict["l_d2_fake"] = l_d2_fake\n'
            '                loss_dict["out_d2_fake"] = torch.mean(fake_d2_pred.detach())\n'
            '\n'
            '            self.scaler_d2.scale((l_d2_real + l_d2_fake) / self.accum_iters).backward()\n'
            '\n'
            '            if apply_gradient:\n'
            '                if self.grad_sync is not None:\n'
            '                    self.grad_sync.all_reduce_grads(self.get_bare_model(self.net_d2))\n'
            '                self.scaler_d2.unscale_(self.optimizer_d2)\n'
            '                grad_norm_d2 = get_total_norm(\n'
            '                    [p.grad for p in self.net_d2.parameters() if p.grad is not None],\n'
            '                    foreach=True,\n'
            '                ).detach()\n'
            '\n'
            '                loss_dict["grad_norm_d2"] = grad_norm_d2\n'
            '\n'
            '                if self.grad_clip:\n'
            '                    clip_grads_with_norm_(\n'
            '                        self.net_d2.parameters(),\n'
            '                        self.grad_clip_max_norm,\n'
            '                        grad_norm_d2,\n'
            '                        foreach=True,\n'
            '                    )\n'
            '                # the GradScaler skips the step on non-finite gradients\n'
            '                self.scaler_d2.step(self.optimizer_d2)\n'
            '                update_grad_scaler(self.scaler_d2, self.use_loss_scaling)\n'
            '                loss_dict["scale_d2"] = grad_scaler_scale(self.scaler_d2)\n'
            '                self.optimizer_d2.zero_grad(set_to_none=set_to_none)\n'
            '                assert self._d2_optim_idx is not None\n'
            '                self.optimizers_skipped[self._d2_optim_idx] = False\n'
            '\n'
            '        # detached, so the autograd graph of this step is freed now\n'
        ),
        "applied_marker": 'cri_gan2 = self.losses.get("l_g_gan2")',
        "description": ("Deux discriminateurs : entraîne D2 avec sa propre perte.", '2-discriminator support: train net_d2 on its own real/fake loss with its own scaler and optimizer (skippable via skip_d2_update); D1 skip flag uses self._d_optim_idx instead of [-1].'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": '        if self.net_d is not None:\n            self.save_network(\n                self.net_d, "net_d", self.opt.path.resume_models, current_iter, "params"\n            )\n\n        self.save_training_state(epoch, current_iter)\n',
        "new": '        if self.net_d is not None:\n            self.save_network(\n                self.net_d, "net_d", self.opt.path.resume_models, current_iter, "params"\n            )\n\n        if self.net_d2 is not None:\n            self.save_network(\n                self.net_d2,\n                "net_d2",\n                self.opt.path.resume_models,\n                current_iter,\n                "params",\n            )\n\n        self.save_training_state(epoch, current_iter)\n',
        "description": (
            ("Deux discriminateurs : sauvegarde les poids de D2.", "2-discriminator support: persist net_d2's weights on checkpoint save, mirroring net_d.")
        ),
    },
    {
        # Port of the TFDAT v2 hook (Kim2091/traiNNer-redux-1, branch tfdat-v2, f0e10ca).
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                        loss_dict[label] = weighted_l_g_loss\n'
            '\n'
            '                # A non-finite loss makes the grads non-finite'
        ),
        "new": (
            '                        loss_dict[label] = weighted_l_g_loss\n'
            '\n'
            '                # Auxiliary losses exposed by the generator itself (e.g. TFDAT\n'
            '                # optical flow supervision), already weighted and annealed.\n'
            '                get_aux_losses = getattr(\n'
            '                    self.get_bare_model(self.net_g), "get_aux_losses", None\n'
            '                )\n'
            '                if callable(get_aux_losses):\n'
            '                    for aux_label, aux_loss in get_aux_losses(self.current_iter).items():\n'
            '                        l_g_total += aux_loss / self.accum_iters\n'
            '                        loss_dict[aux_label] = aux_loss\n'
            '\n'
            '                # A non-finite loss makes the grads non-finite'
        ),
        "description": ("Pertes auxiliaires : supervision progressive du flux TFDAT v2.", 'Generator auxiliary losses (get_aux_losses) - TFDAT v2 annealed flow supervision.'),
    },
    # --- Delayed GAN start: fixed iteration (gan_start_iter) or automatic on a
    # validation PSNR plateau (gan_auto_*), optional LR schedule restart ---
    {
        "engine": "redux",
        "path": "traiNNer/utils/redux_options.py",
        "old": (
            '    # as part of this change. Treat it as a reasonable default, not a proven\n'
            '    # improvement.\n'
        ),
        "new": (
            '    # as part of this change. Treat it as a reasonable default, not a proven\n'
            '    # improvement.\n'
            '    gan_start_iter: Annotated[\n'
            '        int,\n'
            '        Meta(\n'
            '            description="Iteration at which the GAN starts. Before it, the generator trains on its other losses only: no GAN loss (l_g_gan / l_g_gan2) and no discriminator update. 0 = GAN active from the start. With gan_auto_start, this is the latest start (used when no PSNR plateau is detected before it)."\n'
            '        ),\n'
            '    ] = 0\n'
            '    gan_auto_start: Annotated[\n'
            '        bool,\n'
            '        Meta(\n'
            '            description="Start the GAN automatically when the validation PSNR stops improving. Needs validation with a PSNR metric; without it, the GAN starts at gan_start_iter (or gan_auto_min_iter)."\n'
            '        ),\n'
            '    ] = False\n'
            '    gan_auto_patience: Annotated[\n'
            '        int,\n'
            '        Meta(\n'
            '            description="gan_auto_start: number of validations without a PSNR gain larger than gan_auto_min_delta before the GAN starts."\n'
            '        ),\n'
            '    ] = 3\n'
            '    gan_auto_min_delta: Annotated[\n'
            '        float,\n'
            '        Meta(\n'
            '            description="gan_auto_start: smallest PSNR gain (dB) counted as an improvement."\n'
            '        ),\n'
            '    ] = 0.05\n'
            '    gan_auto_min_iter: Annotated[\n'
            '        int,\n'
            '        Meta(description="gan_auto_start: the GAN never starts before this iteration."),\n'
            '    ] = 20000\n'
            '    gan_restart_lr: Annotated[\n'
            '        bool,\n'
            '        Meta(\n'
            '            description="When a delayed GAN starts, restart every LR scheduler from the initial LR: scheduler milestones then count from the GAN start, like a separate GAN training run."\n'
            '        ),\n'
            '    ] = False\n'
        ),
        "description": ("GAN différé : ajoute les options de démarrage du GAN.", 'delayed GAN: TrainOptions fields gan_start_iter, gan_auto_*, gan_restart_lr.'),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            '        self.adaptive_d_threshold = train_opt.adaptive_d_threshold\n'
        ),
        "new": (
            '        self.adaptive_d_threshold = train_opt.adaptive_d_threshold\n'
            '        self.gan_start_iter = train_opt.gan_start_iter\n'
            '        self.gan_auto_start = train_opt.gan_auto_start\n'
            '        self.gan_auto_patience = train_opt.gan_auto_patience\n'
            '        self.gan_auto_min_delta = train_opt.gan_auto_min_delta\n'
            '        self.gan_auto_min_iter = train_opt.gan_auto_min_iter\n'
            '        self.gan_restart_lr = train_opt.gan_restart_lr\n'
            '        # Iteration at which the GAN started (None = not yet) and the PSNR plateau\n'
            '        # tracker of gan_auto_start. Saved in the training state for resume.\n'
            '        self.gan_started_iter: int | None = None\n'
            '        self.gan_auto_best: float | None = None\n'
            '        self.gan_auto_bad = 0\n'
            '        if self.net_d is not None and self.gan_auto_start:\n'
            '            val_opt = self.opt.val\n'
            '            if val_opt is None or not val_opt.val_enabled or not val_opt.metrics_enabled:\n'
            '                self.gan_auto_start = False\n'
            '                if self.gan_start_iter <= 0:\n'
            '                    self.gan_start_iter = self.gan_auto_min_iter\n'
            '                logger.warning(\n'
            '                    "GAN auto start needs validation with metrics: GAN starts at iteration %d instead.",\n'
            '                    self.gan_start_iter,\n'
            '                )\n'
            '            else:\n'
            '                logger.info(\n'
            '                    "GAN auto start: when the validation PSNR gains less than %.3f dB over %d validation(s), not before iteration %d%s.",\n'
            '                    self.gan_auto_min_delta,\n'
            '                    self.gan_auto_patience,\n'
            '                    self.gan_auto_min_iter,\n'
            '                    f", at the latest at iteration {self.gan_start_iter}"\n'
            '                    if self.gan_start_iter > 0\n'
            '                    else "",\n'
            '                )\n'
            '        if self.net_d is not None and not self.gan_auto_start and self.gan_start_iter > 0:\n'
            '            logger.info(\n'
            '                "GAN delayed: GAN losses and discriminator updates start at iteration %d.",\n'
            '                self.gan_start_iter,\n'
            '            )\n'
        ),
        "description": ("GAN différé : lit et affiche les options au démarrage.", 'delayed GAN: read the options in init_training_settings and log the mode.'),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            '    def optimize_parameters(\n'
            '        self, current_iter: int, current_accum_iter: int, apply_gradient: bool\n'
            '    ) -> None:\n'
        ),
        "new": (
            '    def _gan_active(self, current_iter: int) -> bool:\n'
            '        """Delayed GAN start (gan_start_iter / gan_auto_start)."""\n'
            '        if self.gan_started_iter is None:\n'
            '            if not self.gan_auto_start and self.gan_start_iter <= 0:\n'
            '                return True  # standard behaviour: GAN from the start\n'
            '            if self.gan_start_iter > 0 and current_iter >= self.gan_start_iter:\n'
            '                self._start_gan(\n'
            '                    current_iter,\n'
            '                    "latest start reached, no PSNR plateau detected"\n'
            '                    if self.gan_auto_start\n'
            '                    else "gan_start_iter",\n'
            '                )\n'
            '        return self.gan_started_iter is not None and current_iter >= self.gan_started_iter\n'
            '\n'
            '    def _start_gan(self, start_iter: int, reason: str) -> None:\n'
            '        self.gan_started_iter = start_iter\n'
            '        logger = get_root_logger()\n'
            '        logger.info("GAN starts at iteration %d (%s).", start_iter, reason)\n'
            '        if self.gan_restart_lr:\n'
            '            for scheduler in self.schedulers:\n'
            '                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):\n'
            '                    continue\n'
            '                for group in scheduler.optimizer.param_groups:\n'
            '                    group["lr"] = group.get("initial_lr", group["lr"])\n'
            '                scheduler.last_epoch = 0\n'
            '                scheduler._last_lr = [  # pyright: ignore[reportAttributeAccessIssue]\n'
            '                    group["lr"] for group in scheduler.optimizer.param_groups\n'
            '                ]\n'
            '            logger.info(\n'
            '                "LR schedule restarted: scheduler milestones now count from the GAN start."\n'
            '            )\n'
            '\n'
            '    def _gan_auto_check(self, current_iter: int) -> None:\n'
            '        """gan_auto_start: PSNR plateau check, called after each validation."""\n'
            '        if (\n'
            '            not self.gan_auto_start\n'
            '            or self.gan_started_iter is not None\n'
            '            or self.net_d is None\n'
            '        ):\n'
            '            return\n'
            '        logger = get_root_logger()\n'
            '        psnr_key = next((k for k in self.metric_results if "psnr" in k.lower()), None)\n'
            '        if psnr_key is None:\n'
            '            self.gan_auto_start = False\n'
            '            if self.gan_start_iter <= 0:\n'
            '                self.gan_start_iter = max(self.gan_auto_min_iter, current_iter + 1)\n'
            '            logger.warning(\n'
            '                "GAN auto start: no PSNR metric in validation, GAN starts at iteration %d instead.",\n'
            '                self.gan_start_iter,\n'
            '            )\n'
            '            return\n'
            '        psnr = float(self.metric_results[psnr_key])\n'
            '        if self.gan_auto_best is None or psnr > self.gan_auto_best + self.gan_auto_min_delta:\n'
            '            self.gan_auto_best = psnr\n'
            '            self.gan_auto_bad = 0\n'
            '        else:\n'
            '            self.gan_auto_bad += 1\n'
            '        logger.info(\n'
            '            "GAN auto start: PSNR %.4f dB (reference %.4f dB), %d/%d validation(s) without gain.",\n'
            '            psnr,\n'
            '            self.gan_auto_best,\n'
            '            self.gan_auto_bad,\n'
            '            self.gan_auto_patience,\n'
            '        )\n'
            '        if (\n'
            '            self.gan_auto_bad >= self.gan_auto_patience\n'
            '            and current_iter >= self.gan_auto_min_iter\n'
            '        ):\n'
            '            self._start_gan(\n'
            '                current_iter + 1, f"PSNR plateau at {self.gan_auto_best:.4f} dB"\n'
            '            )\n'
            '\n'
            '    def optimize_parameters(\n'
            '        self, current_iter: int, current_accum_iter: int, apply_gradient: bool\n'
            '    ) -> None:\n'
        ),
        "description": ("GAN différé : démarrage, reprise du LR et détection de plateau PSNR.", 'delayed GAN: _gan_active / _start_gan (optional LR restart) / _gan_auto_check (PSNR plateau).'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '        n_samples = self.gt.shape[0]\n'
            '\n'
            '        inputs = {'
        ),
        "new": (
            '        # USRS: per-iteration CPU decisions, taken before the training step (which\n'
            '        # may be recorded as a CUDA graph): delayed GAN start and phase losses.\n'
            '        self._uss_gan_active = self._gan_active(current_iter)\n'
            '        if not self._uss_gan_active:\n'
            '            # D optimizers flagged as skipped: their LR scheduler does not step\n'
            '            # either (same behaviour as an adaptive_d pause).\n'
            '            for idx in (self._d_optim_idx, self._d2_optim_idx):\n'
            '                if idx is not None:\n'
            '                    self.optimizers_skipped[idx] = True\n'
            '        self._uss_losses = self._uss_phase_losses(current_iter)\n'
            '\n'
            '        n_samples = self.gt.shape[0]\n'
            '\n'
            '        inputs = {'
        ),
        "description": ("GAN différé et pertes par phase : décisions à chaque itération.", 'delayed GAN + phase losses: per-iteration decisions in optimize_parameters.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '        loss_dict: dict[str, Tensor | float] = OrderedDict()\n'
            '        l_g_finite: Tensor | None = None\n'
        ),
        "new": (
            '        # Before the GAN start: no GAN loss for G, no D update.\n'
            '        gan_active = self._uss_gan_active\n'
            '        if not gan_active:\n'
            '            skip_d_update = True\n'
            '            skip_d2_update = True\n'
            '\n'
            '        loss_dict: dict[str, Tensor | float] = OrderedDict()\n'
            '        l_g_finite: Tensor | None = None\n'
        ),
        "description": ("GAN différé : suspend la mise à jour de D1 et D2 avant le GAN.", 'delayed GAN: skip both discriminator updates before the GAN start.'),
    },
    {
        # Anchored below the `target = ...` line: runner.py's SpanC multi-scale
        # patcher rewrites that line (self.gt -> gt_for_loss), so it must stay
        # right after the `for` line.
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            '                    if loss.loss_weight < 0:\n'
        ),
        "new": (
            '                    if not gan_active and label in ("l_g_gan", "l_g_gan2"):\n'
            '                        continue\n'
            '\n'
            '                    if loss.loss_weight < 0:\n'
        ),
        "description": ("GAN différé : suspend les pertes GAN du générateur avant le GAN.", 'delayed GAN: leave out the generator GAN losses before the GAN start.'),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            '            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)\n'
        ),
        "new": (
            '            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)\n'
            '            self._gan_auto_check(current_iter)\n'
        ),
        "description": ("GAN différé : vérifie le plateau PSNR après chaque validation.", 'delayed GAN: PSNR plateau check after each validation (gan_auto_start).'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/base_model.py',
        "old": (
            '                if self.net_g_ema is not None:\n'
            '                    state["ema_step"] = self.net_g_ema.step\n'
        ),
        "new": (
            '                if getattr(self, "gan_started_iter", None) is not None or getattr(\n'
            '                    self, "gan_auto_best", None\n'
            '                ) is not None:\n'
            '                    state["gan_start"] = {  # pyright: ignore[reportGeneralTypeIssues]\n'
            '                        "started_iter": self.gan_started_iter,  # pyright: ignore[reportAttributeAccessIssue]\n'
            '                        "auto_best": self.gan_auto_best,  # pyright: ignore[reportAttributeAccessIssue]\n'
            '                        "auto_bad": self.gan_auto_bad,  # pyright: ignore[reportAttributeAccessIssue]\n'
            '                    }\n'
            '                if self.net_g_ema is not None:\n'
            '                    state["ema_step"] = self.net_g_ema.step\n'
        ),
        "description": ("GAN différé : sauvegarde l’état de démarrage du GAN.", 'delayed GAN: save the GAN start state in the training state.'),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/base_model.py",
        "old": (
            '        current_iter = resume_state["iter"]\n'
        ),
        "new": (
            '        current_iter = resume_state["iter"]\n'
            '        gan_state = resume_state.get("gan_start")\n'
            '        if gan_state is not None and hasattr(self, "gan_started_iter"):\n'
            '            self.gan_started_iter = gan_state["started_iter"]\n'
            '            self.gan_auto_best = gan_state["auto_best"]\n'
            '            self.gan_auto_bad = gan_state["auto_bad"]\n'
            '        elif 0 < getattr(self, "gan_start_iter", 0) <= current_iter:\n'
            '            # State saved without the GAN start record: the GAN is already running,\n'
            '            # so mark it started (no LR restart).\n'
            '            self.gan_started_iter = self.gan_start_iter\n'
        ),
        "description": ("GAN différé : restaure l’état de démarrage du GAN à la reprise.", 'delayed GAN: restore the GAN start state on resume.'),
    },
    {
        # GRFormer: torch.clamp(cuda tensor, max=<cpu tensor>) fails on GPU ("Expected
        # all tensors to be on the same device ... cuda:0 and cpu"). A float bound is the
        # same value on any device.
        "engine": "neosr",
        "path": "neosr/archs/grformer_arch.py",
        "old": (
            '            self.logit_scale, max=torch.log(torch.tensor(1.0 / 0.01))\n'
        ),
        "new": (
            '            self.logit_scale, max=4.605170185988092  # log(1 / 0.01)\n'
        ),
        "description": ("GRFormer : borne scalaire pour éviter un conflit CPU/GPU.", "GRFormer: clamp bound as a float (CPU tensor bound failed on GPU)."),
    },
    # --- Phase degradations (PSNR profile -> GAN profile, linear ramp after the
    # GAN start). Inert without _usr_studio_deg_phase.json (written by runner.py).
    {
        "engine": "redux",
        "path": "traiNNer/models/realesrgan_model.py",
        "old": (
            '    @torch.no_grad()\n'
            '    def feed_data(self, data: DataFeed) -> None:\n'
        ),
        "new": (
            '    def _uss_deg_phase(self) -> None:\n'
            '        """USRS phase degradations: blend the OTF options from the PSNR profile to\n'
            '        the GAN profile (_usr_studio_deg_phase.json, written by the studio at launch).\n'
            '        Before the GAN start: PSNR profile. After it: linear ramp over `ramp` iterations."""\n'
            '        if not hasattr(self, "_uss_phase"):\n'
            '            self._uss_phase = None\n'
            '            self._uss_phase_alpha = 0.0\n'
            '            self._uss_phase_step = -1\n'
            '            try:\n'
            '                import json as _uss_j\n'
            '\n'
            '                _uss_fp = osp.join(\n'
            '                    osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))),\n'
            '                    "_usr_studio_deg_phase.json",\n'
            '                )\n'
            '                if osp.exists(_uss_fp):\n'
            '                    with open(_uss_fp, encoding="utf-8") as f:\n'
            '                        self._uss_phase = _uss_j.load(f)\n'
            '            except Exception:\n'
            '                self._uss_phase = None\n'
            '        phase = self._uss_phase\n'
            '        if not phase:\n'
            '            return\n'
            '        it = getattr(self, "_uss_iter", 0)\n'
            '        start = getattr(self, "gan_started_iter", None)\n'
            '        if start is None and getattr(self, "net_d", None) is not None:\n'
            '            delayed = getattr(self, "gan_auto_start", False) or getattr(\n'
            '                self, "gan_start_iter", 0\n'
            '            ) > 0\n'
            '            if not delayed:\n'
            '                start = 0  # GAN active from the start\n'
            '        ramp = max(0, int(phase.get("ramp", 0)))\n'
            '        if start is None or it < start:\n'
            '            alpha = 0.0\n'
            '        elif ramp == 0:\n'
            '            alpha = 1.0\n'
            '        else:\n'
            '            alpha = min(1.0, (it - start) / ramp)\n'
            '        self._uss_phase_alpha = alpha\n'
            '        for key, (v1, v2) in phase.get("base", {}).items():\n'
            '            setattr(self.opt, key, self._uss_lerp(v1, v2, alpha))\n'
            '        step = int(alpha * 10)\n'
            '        if step != self._uss_phase_step:\n'
            '            self._uss_phase_step = step\n'
            '            get_root_logger().info(\n'
            '                "OTF degradations: %s (GAN profile %d%%).",\n'
            '                "PSNR profile" if alpha <= 0 else "GAN profile" if alpha >= 1 else "transition",\n'
            '                round(alpha * 100),\n'
            '            )\n'
            '\n'
            '    def _uss_phase_custom(self, opt: dict) -> dict:\n'
            '        """Phase blend for the custom degradations (sidecar dict of the custom hook)."""\n'
            '        phase = getattr(self, "_uss_phase", None)\n'
            '        if not phase or not phase.get("custom"):\n'
            '            return opt\n'
            '        alpha = getattr(self, "_uss_phase_alpha", 0.0)\n'
            '        opt = dict(opt)\n'
            '        for key, (v1, v2) in phase["custom"].items():\n'
            '            opt[key] = self._uss_lerp(v1, v2, alpha)\n'
            '        return opt\n'
            '\n'
            '    @staticmethod\n'
            '    def _uss_lerp(v1, v2, alpha):\n'
            '        if alpha <= 0:\n'
            '            return v1\n'
            '        if alpha >= 1:\n'
            '            return v2\n'
            '        if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)) and len(v1) == len(v2):\n'
            '            return [RealESRGANModel._uss_lerp(a, b, alpha) for a, b in zip(v1, v2)]\n'
            '        num = (int, float)\n'
            '        if isinstance(v1, num) and isinstance(v2, num) and not isinstance(v1, bool) and not isinstance(v2, bool):\n'
            '            v = v1 + (v2 - v1) * alpha\n'
            '            return int(round(v)) if isinstance(v1, int) and isinstance(v2, int) else v\n'
            '        return v2 if alpha >= 0.5 else v1\n'
            '\n'
            '    @torch.no_grad()\n'
            '    def feed_data(self, data: DataFeed) -> None:\n'
        ),
        "description": ("Dégradations par phase : ajoute l’interpolation à RealESRGANModel.", 'phase degradations: _uss_deg_phase / _uss_phase_custom / _uss_lerp on RealESRGANModel.'),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/realesrgan_model.py",
        "old": (
            '            with cudnn_benchmark_disabled():\n'
            '                ori_h, ori_w = self.gt.size()[2:4]\n'
        ),
        "new": (
            '            self._uss_deg_phase()\n'
            '            with cudnn_benchmark_disabled():\n'
            '                ori_h, ori_w = self.gt.size()[2:4]\n'
        ),
        "description": ("Dégradations par phase : interpole les options OTF à chaque appel.", 'phase degradations: blend the OTF options at each feed_data.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/base_model.py',
        "old": (
            '    def set_current_iter(self, iter_: int) -> None:\n'
            '        self.current_iter = iter_\n'
        ),
        "new": (
            '    def set_current_iter(self, iter_: int) -> None:\n'
            '        self.current_iter = iter_\n'
            '        self._uss_iter = iter_  # read by the phase degradations (feed_data)\n'
        ),
        "description": ("Dégradations par phase : suit l’itération des dégradations.", 'phase degradations: record the current iteration for feed_data.'),
    },
    # --- Phase losses (PSNR weights -> GAN weights, linear ramp after the GAN start).
    # Inert without _usr_studio_loss_phase.json (written by runner.py). Every loss of
    # either profile is in the config (so it is built at start, no VRAM surprise at the
    # GAN start); the sidecar holds [PSNR weight, GAN weight] per loss type, and a loss
    # whose current weight is 0 is not computed.
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            '    def _apply_eco(self) -> None:\n'
        ),
        "new": (
            '    def _uss_phase_losses(self, current_iter: int):\n'
            '        """USRS phase losses: (label, loss) pairs to compute at this iteration, with\n'
            '        loss_weight blended from the PSNR profile to the GAN profile."""\n'
            '        if not hasattr(self, "_uss_lphase"):\n'
            '            self._uss_lphase = {}\n'
            '            self._uss_lphase_step = -1\n'
            '            try:\n'
            '                import json as _uss_j\n'
            '\n'
            '                _uss_fp = osp.join(\n'
            '                    osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))),\n'
            '                    "_usr_studio_loss_phase.json",\n'
            '                )\n'
            '                if osp.exists(_uss_fp):\n'
            '                    with open(_uss_fp, encoding="utf-8") as f:\n'
            '                        _uss_d = _uss_j.load(f) or {}\n'
            '                    self._uss_lphase_ramp = max(0, int(_uss_d.get("ramp", 0)))\n'
            '                    for _t, (_w1, _w2) in (_uss_d.get("weights") or {}).items():\n'
            '                        self._uss_lphase[loss_type_to_label(_t)] = (float(_w1), float(_w2))\n'
            '            except Exception:\n'
            '                self._uss_lphase = {}\n'
            '        if not self._uss_lphase:\n'
            '            return list(self.losses.items())\n'
            '        start = getattr(self, "gan_started_iter", None)\n'
            '        if start is None and getattr(self, "net_d", None) is not None:\n'
            '            delayed = getattr(self, "gan_auto_start", False) or getattr(\n'
            '                self, "gan_start_iter", 0\n'
            '            ) > 0\n'
            '            if not delayed:\n'
            '                start = 0  # GAN active from the start\n'
            '        ramp = self._uss_lphase_ramp\n'
            '        if start is None or current_iter < start:\n'
            '            alpha = 0.0\n'
            '        elif ramp == 0:\n'
            '            alpha = 1.0\n'
            '        else:\n'
            '            alpha = min(1.0, (current_iter - start) / ramp)\n'
            '        out = []\n'
            '        for label, loss in self.losses.items():\n'
            '            ws = self._uss_lphase.get(label)\n'
            '            if ws is not None:\n'
            '                loss.loss_weight = ws[0] + (ws[1] - ws[0]) * alpha\n'
            '                if loss.loss_weight == 0:\n'
            '                    continue  # off in this phase: not computed\n'
            '            out.append((label, loss))\n'
            '        step = int(alpha * 10)\n'
            '        if step != self._uss_lphase_step:\n'
            '            self._uss_lphase_step = step\n'
            '            get_root_logger().info(\n'
            '                "Losses: %s (GAN profile %d%%).",\n'
            '                "PSNR profile" if alpha <= 0 else "GAN profile" if alpha >= 1 else "transition",\n'
            '                round(alpha * 100),\n'
            '            )\n'
            '        return out\n'
            '\n'
            '    def _apply_eco(self) -> None:\n'
        ),
        "description": ("Pertes par phase : interpole les poids des pertes dans SRModel.", 'phase losses: _uss_phase_losses on SRModel (blended loss weights).'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                for label, loss in self.losses.items():\n'
            '                    target = '
        ),
        "new": (
            '                for label, loss in self._uss_losses:\n'
            '                    target = '
        ),
        "description": ("Pertes par phase : applique les pertes de la phase en cours.", 'phase losses: iterate over the losses of the current phase.'),
    },
    # Non-finite gradient guard. The engine only checks the LOSS for NaN/Inf: without
    # AMP the GradScaler is a no-op, so one Inf gradient (finite loss) went through
    # clip_grad_norm_ (Inf/Inf = NaN) into optimizer.step() and turned every weight,
    # EMA included, into NaN (Nerve v2 at 85.7k, just after the GAN start). Skip the
    # step instead; stop after 10 consecutive bad generator gradients.
    # MambaIR/MambaIRv2 EMA-unwrap fix (traiNNer-redux sr_model.py::infer_tiled /
    # infer_tiled_context_crop) intentionally NOT registered yet: the arch-name
    # dispatch branch it patches is itself part of a custom MambaIR integration that
    # isn't currently bundled in custom_archs/ (mambair_arch.py/mambairv2_arch.py
    # aren't shipped there) — nothing to patch in a fresh engine clone right now.
    # TODO: register once the MambaIR custom-arch bundle (including whatever adds the
    # MambaIR/MambaIRv2 branch to infer_tiled) is formalized. Original fix documented
    # in Changelog Dev for manual reapplication meanwhile: unwrap
    # `getattr(net, "ema_model", net)` before checking
    # `actual_net.__class__.__name__ in ("MambaIR", "MambaIRv2")`.
    {
        "engine": "neosr",
        "path": "neosr/data/__init__.py",
        "old": '            "prefetch_factor": 8,\n',
        "new": '            "prefetch_factor": 8 if num_workers > 0 else None,\n',
        "description": (
            "DataLoader NeoSR : active le prefetch uniquement avec des workers.",
            "NeoSR DataLoader: enable prefetch only with multiprocessing workers.",
        ),
    },
    {
        "engine": "neosr",
        "path": "neosr/models/image.py",
        "old": (
            "        if with_metrics:\n"
            "            for metric in self.metric_results:\n"
            "                self.metric_results[metric] = self.metric_results[metric] / _idx + 1  # type: ignore[reportPossiblyUnboundVariable]\n"
        ),
        "new": (
            "        if with_metrics and len(dataloader):\n"
            "            for metric in self.metric_results:\n"
            "                self.metric_results[metric] /= len(dataloader)\n"
        ),
        "description": (
            "Validation NeoSR : divise les mesures par le nombre d’images.",
            "NeoSR validation: divide metric totals by the image count.",
        ),
    },
    {
        "engine": "neosr",
        "path": "train.py",
        "old": '                            opt["datasets"]["val"].get("save_img", True),\n',
        "new": (
            '                            opt["datasets"]["val"].get("save_img", opt["val"].get("save_img", True)),\n'
        ),
        "description": (
            "Validation NeoSR : respecte l’option globale de sauvegarde des images.",
            "NeoSR validation: honour the global save-images option.",
        ),
    },
    {
        "engine": "neosr",
        "path": "train.py",
        "old": '                int(current_iter / accumulate),\n',
        "new": '                min(current_iter, total_iters) // accumulate,\n',
        "description": (
            "Validation finale NeoSR : affiche la dernière itération entraînée.",
            "NeoSR final validation: report the last completed iteration.",
        ),
    },
    # NeoSR GAN (upstream bugs, still in neosr-project/neosr master 31c7022):
    # 1. the generator's adversarial term ran D under torch.inference_mode(), so
    #    l_g_gan carried no gradient and the GAN never trained the generator;
    # 2. every D forward ran in eval mode, so spectral norm never ran its power
    #    iteration: sigma stayed a random estimate and D's outputs blew up
    #    (out_d_real ~1e7, losses ~1e6 within 20 iterations with DUnet).
    {
        "engine": "neosr",
        "path": "neosr/models/image.py",
        "old": (
            "                # switch to eval mode\n"
            "                self.net_d.eval()\n"
            "                with torch.inference_mode():\n"
            "                    fake_g_pred = self.net_d(self.output)  # type: ignore[reportCallIssue,reportOptionalCall]\n"
        ),
        "new": (
            "                # USRS: D is frozen (requires_grad False) during the G step; the\n"
            "                # adversarial term keeps its graph to G (inference_mode dropped it).\n"
            "                fake_g_pred = self.net_d(self.output)  # type: ignore[reportCallIssue,reportOptionalCall]\n"
        ),
        "description": (
            "GAN NeoSR : la perte adversariale entraîne enfin le générateur (inference_mode retiré).",
            "NeoSR GAN: the adversarial loss now trains the generator (inference_mode removed).",
        ),
    },
    {
        "engine": "neosr",
        "path": "neosr/models/image.py",
        "old": (
            "                    # switch to eval mode\n"
            "                    self.net_d.eval()\n"
            "                    # real\n"
        ),
        "new": (
            "                    # USRS: train mode, so spectral norm runs its power iteration\n"
            "                    # (in eval mode it never updated and D's outputs blew up).\n"
            "                    # real\n"
        ),
        "description": (
            "GAN NeoSR : D en mode entraînement (norme spectrale mise à jour, plus d'explosion).",
            "NeoSR GAN: D forwards in train mode (spectral norm updated, no blow-up).",
        ),
    },
    {
        # NeoSR (upstream): optimize_parameters() counts the accumulation step, then
        # calls closure(), which counted it again: with accumulate N the optimizers
        # stepped every N/2 batches. closure() no longer counts.
        "engine": "neosr",
        "path": "neosr/models/image.py",
        "old": (
            "                p.requires_grad = False\n"
            "\n"
            "        # increment accumulation counter\n"
            "        self.n_accumulated += 1\n"
            "        # reset accumulation counter\n"
            "        if self.n_accumulated >= self.accum_iters:\n"
            "            self.n_accumulated = 0\n"
        ),
        "new": (
            "                p.requires_grad = False\n"
            "\n"
            "        # USRS: the accumulation step is counted once, in optimize_parameters()\n"
        ),
        "description": (
            "Accumulation NeoSR : le pas n'est plus compté deux fois (accumulate N = vraiment N).",
            "NeoSR accumulation: the step is no longer counted twice (accumulate N really is N).",
        ),
    },
    {
        # NeoSR Soft Stop: its train loop only saves on KeyboardInterrupt (Ctrl+C). The app
        # stops a run with the USS_STOP_FILE sentinel + CTRL_BREAK, which NeoSR handled
        # neither: after 120 s the app killed it WITHOUT saving. Poll the sentinel once per
        # iteration and reuse the engine's own "Interrupted, saving latest models" path.
        "engine": "neosr",
        "path": "train.py",
        "old": (
            "                iter_timer.start()\n"
            "                train_data = prefetcher.next()  # type: ignore[reportPossiblyUnboundVariable]\n"
        ),
        "new": (
            "                iter_timer.start()\n"
            "                # [USS] Soft Stop: the app writes this file to ask for a save + stop\n"
            "                if __import__('os').environ.get('USS_STOP_FILE') and "
            "osp.exists(__import__('os').environ['USS_STOP_FILE']):\n"
            "                    raise KeyboardInterrupt\n"
            "                train_data = prefetcher.next()  # type: ignore[reportPossiblyUnboundVariable]\n"
        ),
        "description": ("Arrêt propre NeoSR : vérifie le fichier d’arrêt à chaque itération.", "NeoSR Soft Stop: poll the app's stop file each iteration (it was killed unsaved)."),
    },
    {
        # KRGN MeanShift, 2nd step: torch.Tensor(...) (legacy constructor) ignores the default
        # device NeoSR builds the network under, torch.eye() does not -> cuda:0 / cpu mix at
        # construction. torch.tensor(...) follows the default device like eye().
        "engine": "neosr",
        "path": "neosr/archs/krgn_arch.py",
        "old": (
            '        std = torch.Tensor(rgb_std)\n'
            '        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)\n'
            '        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean)\n'
        ),
        "new": (
            '        std = torch.tensor(rgb_std, dtype=torch.float32)\n'
            '        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)\n'
            '        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean, dtype=torch.float32)\n'
        ),
        "description": ("KRGN MeanShift : évite le mélange des tenseurs CPU et CUDA.", "KRGN MeanShift: torch.tensor follows NeoSR's CUDA default device (CPU/CUDA mix)."),
    },
    {
        # OTF crop size gt_size + 32 is never a multiple of 3 (gt_size = 3 x LQ): every
        # x3 OTF run stopped on "Scale mismatches. GT (224, 224) is not 3x ... (74, 74)".
        "engine": "redux",
        "path": "traiNNer/data/realesrgan_dataset.py",
        "old": "        crop_pad_size = self.opt.gt_size + 32\n",
        "new": (
            "        crop_pad_size = self.opt.gt_size + 32\n"
            "        # [USS] multiple of the scale (x3: 224 -> 225), else the LQ/GT check fails\n"
            "        _uss_sc = int(getattr(self.opt, 'scale', 1) or 1)\n"
            "        crop_pad_size = -(-crop_pad_size // _uss_sc) * _uss_sc\n"
        ),
        "description": ("OTF Redux : arrondit la taille des patchs à un multiple de l’échelle.", "Redux OTF: crop/pad size rounded to a multiple of the scale (x3 crashed)."),
    },
    {
        # NeoSR hard-codes a 512 crop: 512 / 3 is not an integer, every x3 OTF run stopped
        # on "Scale mismatches. GT (512, 512) is not 3x of LQ (170, 170)".
        "engine": "neosr",
        "path": "neosr/data/otf_dataset.py",
        "old": "        crop_pad_size = 512\n",
        "new": (
            "        crop_pad_size = 512\n"
            "        # [USS] multiple of the scale (x3: 512 -> 513), else the LQ/GT check fails\n"
            "        _uss_sc = int(self.opt.get('scale', 1) or 1)\n"
            "        crop_pad_size = -(-crop_pad_size // _uss_sc) * _uss_sc\n"
        ),
        "description": ("OTF NeoSR : arrondit le recadrage à un multiple de l’échelle.", "NeoSR OTF: 512 crop rounded to a multiple of the scale (x3 crashed)."),
    },
    {
        # USRS texture metrics (custom_engine/metrics/usrs_texture_metrics.py, injected
        # next to the official metrics): traiNNer/metrics/__init__.py imports each metric
        # module explicitly, so the new file must be imported there to register its
        # calculate_usrs_* functions. Guarded: a missing file never breaks the engine.
        "engine": "redux",
        "path": "traiNNer/metrics/__init__.py",
        "old": "from traiNNer.metrics.topiq import calculate_topiq\n",
        "new": (
            "from traiNNer.metrics.topiq import calculate_topiq\n"
            "\n"
            "try:  # [USS] texture / edge / flat MAE + HF corr / ratio validation metrics\n"
            "    from traiNNer.metrics import usrs_texture_metrics  # noqa: F401\n"
            "except ImportError:\n"
            "    pass\n"
        ),
        "description": ("Métriques de texture USRS : enregistre les métriques calculate_usrs_*.", "USRS texture metrics: register calculate_usrs_* in the metric registry."),
    },
    {
        # Found 2026-11-14 (FT2 resume at 11244): check_resume() only redirected G, G EMA
        # and D to the resume checkpoints, so a resumed 2-discriminator run reloaded D2 from
        # pretrain_network_d2 (the fine-tune start point). Lived only in the engine copy
        # until the 2026-11-26 fresh-clone audit.
        "engine": "redux",
        "path": "traiNNer/utils/misc.py",
        "old": (
            '                        f"Unable to resume, pretrain_network_d not found at path: {basepath}.{model_extensions[0]}"\n'
            "                    )\n"
            "\n"
            '        if opt.path.param_key_g == "params_ema":\n'
        ),
        "new": (
            '                        f"Unable to resume, pretrain_network_d not found at path: {basepath}.{model_extensions[0]}"\n'
            "                    )\n"
            "\n"
            "        # USRS patch: set second discriminator path (network_d2) on resume too.\n"
            "        # Without this, a resume reloaded net_d2 from pretrain_network_d2 (the\n"
            "        # fine-tune start point) instead of the resume_iter checkpoint.\n"
            "        if opt.network_d2 is not None and (\n"
            "            opt.path.ignore_resume_networks is None\n"
            '            or "network_d2" not in opt.path.ignore_resume_networks\n'
            "        ):\n"
            "            model_exists = False\n"
            '            basepath = ""\n'
            "            for ext in model_extensions:\n"
            "                for model_dir in model_dirs:\n"
            '                    basepath = osp.join(model_dir, f"net_d2_{resume_iter}")\n'
            '                    if osp.exists(f"{basepath}.{ext}"):\n'
            '                        opt.path.pretrain_network_d2 = f"{basepath}.{ext}"\n'
            "                        model_exists = True\n"
            "                        print(\n"
            '                            f"Set pretrain_network_d2 to {opt.path.pretrain_network_d2}",\n'
            "                        )\n"
            "            if not model_exists:\n"
            "                raise FileNotFoundError(\n"
            '                    f"Unable to resume, pretrain_network_d2 not found at path: {basepath}.{model_extensions[0]}"\n'
            "                )\n"
            "\n"
            '        if opt.path.param_key_g == "params_ema":\n'
        ),
        "description": ("Reprise : charge aussi les poids de D2 à l’itération de reprise.", "Resume: also point pretrain_network_d2 at net_d2_<resume_iter>."),
    },
    {
        # use_cuda_graph replays one recorded step: anything decided on the CPU per
        # iteration (USRS D2 / delayed GAN / phase losses / aux losses) must disable it.
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '        if self.has_gan and self.adaptive_d:\n'
            '            return "adaptive_d decides on the CPU whether to update the discriminator"\n'
        ),
        "new": (
            '        if self.has_gan and self.adaptive_d:\n'
            '            return "adaptive_d decides on the CPU whether to update the discriminator"\n'
            '        # USRS features that change the step on the CPU from one iteration to the next\n'
            '        if getattr(self, "net_d2", None) is not None:\n'
            '            return "a second discriminator (network_d2) is used"\n'
            '        if self.net_d is not None and (\n'
            '            getattr(self, "gan_auto_start", False) or getattr(self, "gan_start_iter", 0) > 0\n'
            '        ):\n'
            '            return "the GAN start is delayed (gan_start_iter / gan_auto_start)"\n'
            '        self._uss_phase_losses(self.current_iter)\n'
            '        if self._uss_lphase:\n'
            '            return "the loss weights change by phase"\n'
            '        if callable(getattr(self.get_bare_model(self.net_g), "get_aux_losses", None)):\n'
            '            return "the generator adds its own auxiliary losses"\n'
        ),
        "description": ("Graphe CUDA : désactivé avec D2, le GAN différé ou les pertes variables.", 'CUDA graph: off with D2, delayed GAN, phase losses or generator aux losses (CPU-side per-iteration decisions).'),
    },
    {
        # Soft Stop (master): replaces runner._patch_train_sigbreak/_patch_train_stop_sentinel,
        # which target the pre-master train.py loop.
        "engine": 'redux',
        "path": 'traiNNer/training.py',
        "old": '    previous_handler = signal.signal(signal.SIGINT, request_stop)\n',
        "new": (
            '    previous_handler = signal.signal(signal.SIGINT, request_stop)\n'
            '    if hasattr(signal, "SIGBREAK"):  # [USS] Windows CTRL_BREAK_EVENT -> same graceful stop\n'
            '        signal.signal(signal.SIGBREAK, request_stop)\n'
            "    # [USS] Deterministic stop: the app's stop file, polled after each update.\n"
            '    _uss_stop_file = os.environ.get("USS_STOP_FILE", "")\n'
        ),
        "description": ("Arrêt propre : relie SIGBREAK et lit le chemin du fichier d’arrêt.", "Soft Stop: SIGBREAK wired to request_stop + read the app's stop file path."),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/training.py',
        "old": (
            '                can_recover = True\n'
            '                if not opt.dist:\n'
            '                    interrupted = stop_requested\n'
        ),
        "new": (
            '                can_recover = True\n'
            '                if _uss_stop_file and os.path.exists(_uss_stop_file):\n'
            '                    stop_requested = True\n'
            '                if not opt.dist:\n'
            '                    interrupted = stop_requested\n'
        ),
        "description": ("Arrêt propre : vérifie le fichier d’arrêt après chaque mise à jour.", 'Soft Stop: poll the stop file after each update, then save and stop.'),
    },
    {
        # SpanC multi-scale (master): replaces runner._patch_sr_model_multiscale.
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                assert isinstance(output, Tensor)\n'
            '                l_g_total = torch.zeros((), device=output.device)\n'
        ),
        "new": (
            '                assert isinstance(output, Tensor)\n'
            '                l_g_total = torch.zeros((), device=output.device)\n'
            '\n'
            '                # [USS] SpanC/multi-scale: resize GT if output spatial dims differ\n'
            '                # (e.g. scale_list=[1,2] -> scale=1 sampled -> output=96px, GT=192px)\n'
            '                gt_for_loss = gt\n'
            '                if output.shape[-2:] != gt.shape[-2:]:\n'
            '                    gt_for_loss = F.interpolate(\n'
            '                        gt,\n'
            '                        size=output.shape[-2:],\n'
            '                        mode="bicubic",\n'
            '                        antialias=True,\n'
            '                    ).clamp(0, 1)\n'
        ),
        "description": ("SpanC multi-échelle : aligne la taille des GT sur la sortie.", 'SpanC multi-scale: GT resized to the output size before the losses.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": '                    target = gt\n',
        "new": '                    target = gt_for_loss\n',
        "description": ("SpanC multi-échelle : calcule les pertes avec les GT redimensionnées.", 'SpanC multi-scale: losses use the resized GT.'),
    },
    {
        "engine": 'redux',
        "path": 'traiNNer/models/sr_model.py',
        "old": '                        l_g_loss = loss(output, output_ema, target)\n',
        "new": (
            '                        # [USS] SpanC multi-scale: EMA may sample a different scale\n'
            '                        if output_ema.shape[-2:] != output.shape[-2:]:\n'
            '                            output_ema = F.interpolate(\n'
            '                                output_ema,\n'
            '                                size=output.shape[-2:],\n'
            '                                mode="bicubic",\n'
            '                                antialias=True,\n'
            '                            ).clamp(0, 1)\n'
            '                        l_g_loss = loss(output, output_ema, target)\n'
        ),
        "description": ("SpanC multi-échelle : aligne la taille de la sortie LDL EMA.", 'SpanC multi-scale: LDL EMA output resized to the output size.'),
    },
    {
        # DySample (master): the Triton sampling kernel fails to compile on Pascal.
        "engine": 'redux',
        "path": 'traiNNer/archs/arch_util.py',
        "old": (
            '    return (\n'
            '        x.is_cuda\n'
            '        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)\n'
        ),
        "new": (
            '    return (\n'
            '        x.is_cuda\n'
            '        # USRS patch: the Triton kernel uses sm_70+ PTX (relaxed atomics in backward);\n'
            '        # Pascal (GTX 10xx, sm_61) falls back to grid_sample.\n'
            '        and torch.cuda.get_device_capability(x.device)[0] >= 7\n'
            '        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)\n'
        ),
        "description": ("DySample : réserve le noyau Triton aux GPU sm_70 et ultérieurs.", "DySample: Triton kernel only on sm_70+ (ptxas '.relaxed requires sm_70' on Pascal)."),
    },
    {
        # OTF without AMP (fp32, the usual Pascal setup): memory_format is
        # torch.preserve_format there, which Tensor.contiguous() rejects
        # ("preserve memory format is unsupported by the contiguous operator").
        "engine": "redux",
        "path": "traiNNer/models/realesrgan_model.py",
        "old": "            self.lq = self.lq.contiguous(memory_format=self.memory_format)\n",
        "new": (
            "            self.lq = self.lq.contiguous(\n"
            "                memory_format=torch.contiguous_format\n"
            "                if self.memory_format == torch.preserve_format\n"
            "                else self.memory_format\n"
            "            )  # USRS: contiguous() rejects preserve_format (OTF without AMP)\n"
        ),
        "description": "Redux OTF: LQ contiguous() crashed with preserve_format (OTF without AMP).",
    },
    {
        # compile_losses (on by default upstream) goes through torch.compile/Inductor,
        # which raises GPUTooOldForTriton below sm_70: Pascal keeps eager losses.
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            "                    self.opt.compile_losses\n"
            "                    and isinstance(self.losses[label], COMPILED_BY_DEFAULT)\n"
            '                    and self.device.type == "cuda"\n'
        ),
        "new": (
            "                    self.opt.compile_losses\n"
            "                    and isinstance(self.losses[label], COMPILED_BY_DEFAULT)\n"
            '                    and self.device.type == "cuda"\n'
            "                    # USRS: Inductor/Triton needs sm_70+ (GTX 10xx stays eager)\n"
            "                    and torch.cuda.get_device_capability(self.device)[0] >= 7\n"
        ),
        "description": "compile_losses: skipped below sm_70 (Inductor GPUTooOldForTriton on Pascal).",
    },
    # Adaptive D warm start. The smoothed l_g_gan starts at 0 (and again after a resume,
    # it is not saved): while it climbs from 0, "ema rises above ema × threshold" is true,
    # so D was paused for the first ~ln(1 + (thr-1)/(1-decay)) / (1-decay) iterations
    # (~49 at the defaults 1.02 / 0.999) after the GAN start and after each resume.
    # Small, but needless. Note: once warm, the defaults only pause D when the GAN loss
    # jumps ~21x in one step (L > old × (1 + (thr-1)/(1-decay))); a lower decay (e.g.
    # 0.99 -> 3x) is what makes adaptive_d actually act.
    # Start the EMA at the first GAN loss instead. adaptive_d already disables the CUDA
    # graph, so the bool() sync is fine.
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            "                        if self.adaptive_d:\n"
            "                            l_g_gan_ema = (\n"
        ),
        "new": (
            "                        if self.adaptive_d:\n"
            "                            # USRS: EMA starts at the first GAN loss, not 0\n"
            "                            if not bool(self.l_g_gan_ema):\n"
            "                                self.l_g_gan_ema = l_g_loss.detach().clone()\n"
            "                            l_g_gan_ema = (\n"
        ),
        "description": (
            "Adaptive D : la moyenne de la perte GAN démarre à la 1re valeur (D n'est plus en pause au départ).",
            "Adaptive D: the GAN loss EMA starts at the first value (D no longer paused at the start).",
        ),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/sr_model.py",
        "old": (
            "                        if self.adaptive_d:\n"
            "                            l_g_gan_ema2 = (\n"
        ),
        "new": (
            "                        if self.adaptive_d:\n"
            "                            # USRS: EMA starts at the first GAN loss, not 0\n"
            "                            if not bool(self.l_g_gan_ema2):\n"
            "                                self.l_g_gan_ema2 = l_g_loss.detach().clone()\n"
            "                            l_g_gan_ema2 = (\n"
        ),
        "description": (
            "Adaptive D (D2) : même démarrage de la moyenne à la 1re perte GAN.",
            "Adaptive D (D2): same EMA warm start at the first GAN loss.",
        ),
    },
    {
        # LMDB datasets (traiNNer-redux master could not read LMDB at all; found and
        # tested with the app's LMDB Creator output, NeoSR-compatible layout).
        "engine": "redux",
        "path": 'traiNNer/data/data_util.py',
        "old": (
            '        with open(input_meta_file) as fin_input, open(gt_meta_file) as fin_gt:\n'
            '            input_lmdb_keys = {line.split(".")[0] for line in fin_input}\n'
            '            gt_lmdb_keys = {line.split(".")[0] for line in fin_gt}\n'
        ),
        "new": (
            '        with open(input_meta_file) as fin_input, open(gt_meta_file) as fin_gt:\n'
            '            # USRS: key = name before " (h,w,c)" minus the extension (names may hold dots)\n'
            '            input_lmdb_keys = {line.rsplit(" (", 1)[0].rsplit(".", 1)[0] for line in fin_input if line.strip()}\n'
            '            gt_lmdb_keys = {line.rsplit(" (", 1)[0].rsplit(".", 1)[0] for line in fin_gt if line.strip()}\n'
        ),
        "description": ('LMDB : clés lues correctement depuis meta_info (noms avec des points).', 'LMDB: keys read correctly from meta_info (names containing dots).'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/data_util.py',
        "old": (
            '            process_folder_pair,\n'
            '            input_folders,\n'
            '            gt_folders,\n'
            '            input_key,\n'
            '            gt_key,\n'
        ),
        "new": (
            '            process_folder_pair,\n'
            '            input_folders,\n'
            '            gt_folders,\n'
            '            # USRS: one key per folder (map() iterated over the letters of "lq"/"gt")\n'
            '            [input_key] * len(input_folders),\n'
            '            [gt_key] * len(gt_folders),\n'
        ),
        "description": ('LMDB : chemins appariés lq_path/gt_path (au lieu de l_path/g_path).', 'LMDB: paired keys lq_path/gt_path (instead of l_path/g_path).'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/paired_image_dataset.py',
        "old": (
            '            self.io_backend_opt["db_paths"] = [self.lq_folder, self.gt_folder]\n'
        ),
        "new": (
            '            # USRS: one .lmdb per role (the folder lists were passed as one path)\n'
            '            if len(self.lq_folder) != 1 or len(self.gt_folder) != 1:\n'
            '                raise ValueError(\n'
            '                    "LMDB: use exactly one dataroot_lq and one dataroot_gt .lmdb per dataset."\n'
            '                )\n'
            '            self.io_backend_opt["db_paths"] = [self.lq_folder[0], self.gt_folder[0]]\n'
        ),
        "description": ('LMDB apparié : une base .lmdb par rôle, chemins corrects.', 'LMDB paired: one .lmdb per role, correct paths.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/paired_image_dataset.py',
        "old": (
            '        vips_img_gt = self._read_image(gt_path)\n'
            '        vips_img_lq = self._read_image(lq_path)\n'
        ),
        "new": (
            '        if self.io_backend_opt["type"] == "lmdb":\n'
            '            # USRS: LMDB holds encoded images under the keys, not file paths\n'
            '            vips_img_gt = pyvips.Image.new_from_buffer(self.file_client.get(gt_path, "gt"), "")\n'
            '            vips_img_lq = pyvips.Image.new_from_buffer(self.file_client.get(lq_path, "lq"), "")\n'
            '            vips_img_gt = vips_img_gt.icc_transform("srgb", depth=16 if vips_img_gt.format in ("ushort", "short") else 8)\n'
            '            vips_img_lq = vips_img_lq.icc_transform("srgb", depth=16 if vips_img_lq.format in ("ushort", "short") else 8)\n'
            '        else:\n'
            '            vips_img_gt = self._read_image(gt_path)\n'
            '            vips_img_lq = self._read_image(lq_path)\n'
        ),
        "description": ('LMDB apparié : images décodées depuis la base.', 'LMDB paired: images decoded from the database.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/realesrgan_dataset.py',
        "old": (
            '                with open(osp.join(folder, "meta_info.txt")) as fin:\n'
            '                    self.paths.extend([line.split(".")[0] for line in fin])\n'
        ),
        "new": (
            '                with open(osp.join(folder, "meta_info.txt")) as fin:\n'
            '                    # USRS: same key rule as the paired reader (names may hold dots)\n'
            '                    self.paths.extend([line.rsplit(" (", 1)[0].rsplit(".", 1)[0] for line in fin if line.strip()])\n'
        ),
        "description": ('LMDB OTF : clés lues correctement depuis meta_info.', 'LMDB OTF: keys read correctly from meta_info.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/realesrgan_dataset.py',
        "old": (
            '            self.file_client = FileClient(\n'
            '                self.io_backend_opt.pop("type"), **self.io_backend_opt\n'
            '            )\n'
        ),
        "new": (
            '            # USRS: copy, "type" must stay for the LMDB read below\n'
            '            _usrs_io = dict(self.io_backend_opt)\n'
            '            self.file_client = FileClient(_usrs_io.pop("type"), **_usrs_io)\n'
        ),
        "description": ('LMDB OTF : le type de backend reste disponible.', 'LMDB OTF: the backend type stays available.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/data/realesrgan_dataset.py',
        "old": (
            '        vips_img_gt = vipsimfrompath(gt_path)\n'
        ),
        "new": (
            '        if self.io_backend_opt["type"] == "lmdb":\n'
            '            # USRS: LMDB holds encoded images under the keys, not file paths\n'
            '            vips_img_gt = pyvips.Image.new_from_buffer(self.file_client.get(gt_path, "gt"), "")\n'
            '            vips_img_gt = vips_img_gt.icc_transform("srgb", depth=16 if vips_img_gt.format in ("ushort", "short") else 8)\n'
            '        else:\n'
            '            vips_img_gt = vipsimfrompath(gt_path)\n'
        ),
        "description": ('LMDB OTF : image GT décodée depuis la base.', 'LMDB OTF: GT image decoded from the database.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                        if matching_root is None:\n'
            '                            raise ValueError(\n'
            '                                f"The lq_path {lq_path} does not match any of the provided dataroot_lq paths."\n'
            '                            )\n'
            '\n'
            '                        save_img_dir = osp.join(\n'
            '                            self.opt.path.visualization,\n'
            '                            osp.relpath(\n'
            '                                osp.splitext(lq_path)[0],\n'
            '                                matching_root,\n'
            '                            ),\n'
            '                        )\n'
        ),
        "new": (
            '                        if matching_root is None and (\n'
            '                            dataloader.dataset.opt.io_backend or {}\n'
            '                        ).get("type") == "lmdb":\n'
            '                            # USRS: LMDB validation, lq_path is the database key (no folder, no extension)\n'
            '                            save_img_dir = osp.join(self.opt.path.visualization, lq_path)\n'
            '                        else:\n'
            '                            if matching_root is None:\n'
            '                                raise ValueError(\n'
            '                                    f"The lq_path {lq_path} does not match any of the provided dataroot_lq paths."\n'
            '                                )\n'
            '\n'
            '                            save_img_dir = osp.join(\n'
            '                                self.opt.path.visualization,\n'
            '                                osp.relpath(\n'
            '                                    osp.splitext(lq_path)[0],\n'
            '                                    matching_root,\n'
            '                                ),\n'
            '                            )\n'
        ),
        "description": ('LMDB validation : images sauvées sous le nom de la clé.', 'LMDB validation: images saved under the key name.'),
    },
    {
        "engine": "redux",
        "path": 'traiNNer/models/sr_model.py',
        "old": (
            '                    if not os.path.exists(lr_img_target_path):\n'
            '                        shutil.copy(val_data["lq_path"][0], lr_img_target_path)\n'
        ),
        "new": (
            '                    if not os.path.exists(lr_img_target_path):\n'
            '                        if os.path.isfile(val_data["lq_path"][0]):\n'
            '                            shutil.copy(val_data["lq_path"][0], lr_img_target_path)\n'
            '                        else:  # USRS: LMDB key, not a file: write the LQ tensor\n'
            '                            imwrite(tensor2img(val_data["lq"]), lr_img_target_path)\n'
        ),
        "description": ('LMDB validation : image LR écrite depuis le tenseur.', 'LMDB validation: LR image written from the tensor.'),
    },
    # Fixed OTF enters a separate tensor pipeline before any upstream draws.
    # The legacy Redux phase/custom hooks remain inside the original branch.
    {
        "engine": "redux",
        "path": "traiNNer/models/realesrgan_model.py",
        "fixed_otf": True,
        "old": (
            '    def __init__(self, opt: ReduxOptions) -> None:\n'
            '        super().__init__(opt)\n'
            '\n'
            '        self.queue_lr: Tensor | None = None\n'
        ),
        "new": (
            '    def __init__(self, opt: ReduxOptions) -> None:\n'
            '        from traiNNer.utils.usrs_fixed_otf import load_profile\n'
            '\n'
            '        if opt.is_train and opt.train is not None and load_profile() is not None:\n'
            '            # ECO changes the pair in feed_data as the training iteration advances.\n'
            '            opt.train.eco.enabled = False\n'
            '        super().__init__(opt)\n'
            '\n'
            '        self.queue_lr: Tensor | None = None\n'
        ),
        "description": ("OTF fixe : suspend le mélange ECO des paires Redux.", "Fixed OTF: bypass Redux ECO pair mixing."),
    },
    {
        "engine": "redux",
        "path": "traiNNer/data/realesrgan_dataset.py",
        "fixed_otf": True,
        "old": (
            '        vips_img_gt = vipsimfrompath(gt_path)\n'
            '\n'
            '        # -------------------- Do augmentation for training: flip, rotation -------------------- #\n'
        ),
        "new": (
            '        vips_img_gt = vipsimfrompath(gt_path)\n'
            '        from traiNNer.utils.usrs_fixed_otf import load_profile, redux_sample\n'
            '\n'
            '        fixed = load_profile()\n'
            '        if fixed is not None:\n'
            '            return redux_sample(vips_img_gt, gt_path, fixed, self.opt.scale, self.opt.gt_size)\n'
            '\n'
            '        # -------------------- Do augmentation for training: flip, rotation -------------------- #\n'
        ),
        "description": ("OTF fixe : recadrage et noyaux Redux.", "Fixed OTF: Redux crop and kernels."),
    },
    {
        "engine": "redux",
        "path": "traiNNer/models/realesrgan_model.py",
        "fixed_otf": True,
        "old": (
            '        if self.is_train:\n'
            '            assert (\n'
            '                "gt" in data\n'
        ),
        "new": (
            '        if self.is_train:\n'
            '            from traiNNer.utils.usrs_fixed_otf import feed_fixed, load_profile, save_debug\n'
            '\n'
            '            fixed = load_profile()\n'
            '            if fixed is not None:\n'
            '                feed_fixed(self, data, fixed, self.opt.scale,\n'
            '                           self.opt.datasets["train"].gt_size // self.opt.scale, self.memory_format)\n'
            '                if self.otf_debug:\n'
            '                    save_debug(self, OTF_DEBUG_PATH, self.otf_debug_limit)\n'
            '                return\n'
            '\n'
            '            assert (\n'
            '                "gt" in data\n'
        ),
        "description": ("OTF fixe : synthèse Redux avant les tirages.", "Fixed OTF: Redux synthesis before random draws."),
    },
    {
        "engine": "neosr",
        "path": "neosr/data/otf_dataset.py",
        "fixed_otf": True,
        "old": (
            '        gt_path = self.paths[index]\n'
            '        # avoid errors caused by high latency in reading files\n'
        ),
        "new": (
            '        gt_path = self.paths[index]\n'
            '        from neosr.utils.usrs_fixed_otf import load_profile, neosr_sample\n'
            '\n'
            '        fixed = load_profile()\n'
            '        # avoid errors caused by high latency in reading files\n'
        ),
        "description": ("OTF fixe : charge le profil dans le dataset NeoSR.", "Fixed OTF: load profile in the NeoSR dataset."),
    },
    {
        "engine": "neosr",
        "path": "neosr/data/otf_dataset.py",
        "fixed_otf": True,
        "old": (
            '                # change another file to read\n'
            '                index = random.randint(0, self.__len__())\n'
            '                gt_path = self.paths[index]\n'
        ),
        "new": (
            '                if fixed is None:\n'
            '                    # change another file to read\n'
            '                    index = random.randint(0, self.__len__())\n'
            '                    gt_path = self.paths[index]\n'
        ),
        "description": ("OTF fixe : NeoSR réessaie la même source.", "Fixed OTF: NeoSR retries the same source."),
    },
    {
        "engine": "neosr",
        "path": "neosr/data/otf_dataset.py",
        "fixed_otf": True,
        "old": (
            '        # -------------------- Do augmentation for training: flip, rotation -------------------- #\n'
            '        img_gt = basic_augment(  # type: ignore[assignment]\n'
        ),
        "new": (
            '        if fixed is not None:\n'
            '            return neosr_sample(img_gt, gt_path, fixed, self.opt["scale"], self.opt["patch_size"], self.color)\n'
            '\n'
            '        # -------------------- Do augmentation for training: flip, rotation -------------------- #\n'
            '        img_gt = basic_augment(  # type: ignore[assignment]\n'
        ),
        "description": ("OTF fixe : recadrage et noyaux NeoSR.", "Fixed OTF: NeoSR crop and kernels."),
    },
    {
        "engine": "neosr",
        "path": "neosr/models/otf.py",
        "fixed_otf": True,
        "old": (
            '        if self.is_train:\n'
            '            # training data synthesis\n'
            '            self.gt = data["gt"].to(device=self.device, non_blocking=True)  # type: ignore[union-attr]\n'
        ),
        "new": (
            '        if self.is_train:\n'
            '            from neosr.utils.usrs_fixed_otf import feed_fixed, load_profile\n'
            '\n'
            '            fixed = load_profile()\n'
            '            if fixed is not None:\n'
            '                feed_fixed(self, data, fixed, self.opt["scale"], self.patch_size)\n'
            '                return\n'
            '\n'
            '            # training data synthesis\n'
            '            self.gt = data["gt"].to(device=self.device, non_blocking=True)  # type: ignore[union-attr]\n'
        ),
        "description": ("OTF fixe : synthèse NeoSR avec étapes désactivables.", "Fixed OTF: NeoSR synthesis with optional stages."),
    },
]


def _fixed_otf_sources(engine_root, engine):
    from src.core.otf_custom_degradations import PATCH_CODE, PATCH_FILENAME

    package = {"redux": "traiNNer", "neosr": "neosr"}[engine]
    utils = Path(engine_root) / package / "utils"
    helper = Path(__file__).with_name("usrs_fixed_otf.py")
    return {
        utils / helper.name: helper.read_bytes(),
        utils / PATCH_FILENAME: PATCH_CODE.encode("utf-8"),
    }


def fixed_otf_patches_ready(engine_root, engine):
    """All Fixed dispatch points and both runtime files must be present before launch."""
    try:
        return all(path.read_bytes() == content
                   for path, content in _fixed_otf_sources(engine_root, engine).items()) and all(
            patch["new"] in (Path(engine_root) / patch["path"]).read_text(encoding="utf-8")
            for patch in ENGINE_PATCHES if patch["engine"] == engine and patch.get("fixed_otf")
        )
    except OSError:
        return False


def apply_engine_patches(
    engine_root: str, engine: str, log: Optional[Callable[[str], None]] = None
) -> None:
    """Apply every registered patch for `engine` ("redux" or "neosr") whose target
    file exists under `engine_root` (the traiNNer-redux/ or neosr/ folder itself).

    Idempotent: a patch already applied (new text present) is skipped silently.
    Never raises: if neither the old nor the new text is found (upstream file
    changed shape since the patch was written), logs a warning and moves on —
    a stale patch must never block training or inference.
    """
    fixed_runtime_ready = False
    try:
        if engine in ("redux", "neosr") and any(
            patch["engine"] == engine and patch.get("fixed_otf")
            and (Path(engine_root) / patch["path"]).is_file() for patch in ENGINE_PATCHES
        ):
            for target, content in _fixed_otf_sources(engine_root, engine).items():
                if not target.is_file() or target.read_bytes() != content:
                    target.write_bytes(content)
            fixed_runtime_ready = True
    except OSError as e:
        if log:
            log(tr(f"[PATCH] Installation OTF fixe échouée : {e}", f"[PATCH] Could not install Fixed OTF: {e}"))
    applied = []  # one detail line per patch written this run (summarised in the log)
    total = active = 0  # patches whose target exists / patches now in place
    for patch in ENGINE_PATCHES:
        if patch["engine"] != engine:
            continue
        if patch.get("fixed_otf") and not fixed_runtime_ready:
            continue
        target = os.path.join(engine_root, *patch["path"].split("/"))
        if not os.path.isfile(target):
            continue
        total += 1
        try:
            with open(target, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            if log:
                log(tr(f"[PATCH] Lecture échouée {patch['path']} : {e}", f"[PATCH] Could not read {patch['path']}: {e}"))
            continue
        if patch["new"] in content:
            active += 1
            continue  # already applied
        # A later patch may rewrite part of this one's new text (e.g. the gradient guard
        # inside the 2-discriminator block): a marker then proves it was applied.
        if patch.get("applied_marker") and patch["applied_marker"] in content:
            active += 1
            continue
        if patch["old"] not in content:
            if log:
                log(
                    tr(
                        f"[PATCH] {patch['path']} : motif attendu introuvable "
                        "(fichier upstream modifié ?) — patch ignoré, à vérifier manuellement.",
                        f"[PATCH] {patch['path']}: expected pattern not found (upstream file changed?) — patch skipped. Check manually.",
                    )
                )
            continue
        if patch.get("fixed_otf") and content.count(patch["old"]) != 1:
            if log:
                log(tr(f"[PATCH] Ancrage OTF fixe ambigu dans {patch['path']}.",
                       f"[PATCH] Ambiguous Fixed OTF anchor in {patch['path']}."))
            continue
        try:
            content = content.replace(patch["old"], patch["new"], 1)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            applied.append(f"{patch['path']} — {_desc(patch, 1)}")
            active += 1
        except Exception as e:
            if log:
                log(tr(f"[PATCH] Échec application {patch['path']} : {e}", f"[PATCH] Could not apply patch to {patch['path']}: {e}"))
    if log and total:
        # One summary line instead of one line per patch (a fresh engine gets ~80):
        # "active/total" makes a patch that no longer applies visible at a glance.
        # The patches written this run are listed in usrs_patches.log (engine root).
        where = ""
        if applied:
            detail = os.path.join(engine_root, "usrs_patches.log")
            try:
                with open(detail, "w", encoding="utf-8") as f:
                    f.write("\n".join(applied) + "\n")
                where = tr(f" — {len(applied)} nouveau(x), détail : {detail}",
                           f" — {len(applied)} new, details: {detail}")
            except OSError:
                where = tr(f" — {len(applied)} nouveau(x)", f" — {len(applied)} new")
        log(tr(f"[PATCH] Correctifs moteur actifs : {active}/{total}{where}",
               f"[PATCH] Engine patches active: {active}/{total}{where}"))

def apply_all_known_engines(base_dir: str, log: Optional[Callable[[str], None]] = None) -> None:
    """Convenience wrapper: applies redux patches under <base_dir>/traiNNer-redux and
    neosr patches under <base_dir>/neosr, if those folders exist."""
    apply_engine_patches(os.path.join(base_dir, "traiNNer-redux"), "redux", log)
    apply_engine_patches(os.path.join(base_dir, "neosr"), "neosr", log)
