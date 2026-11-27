"""
model_convert.py — GUI-agnostic model conversion (PTH / FP16 / BF16 / SafeTensors / ONNX).

Reuses the logic validated for the GFISRv2 standalone + tab_tools fixes:
  * SafeTensors save uses .clone() (avoids Windows os error 1224 on mmap'd source),
  * ONNX export of GFISRv2 goes through the arch's custom FFT `symbolic` with
    dynamo=False (legacy exporter — no onnxscript dependency).

Callable from both the CustomTkinter and PySide6 UIs. `log` is an optional callback
receiving progress strings.
"""
from __future__ import annotations

import os

if __package__:
    from .translations import script_tr as tr
else:
    from translations import script_tr as tr


def _load_state(pth: str):
    import torch
    if pth.lower().endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(pth, device="cpu")
    state = torch.load(pth, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for k in ("params_ema", "params_g", "params", "model", "state_dict"):
            if k in state:
                return state[k]
    return state


def _parse_size(value):
    """'960x540' / '960*540' / '960 540' -> (960, 540); anything else -> None."""
    if not value:
        return None
    import re
    m = re.fullmatch(r"\s*(\d+)\s*[x×*, ]\s*(\d+)\s*", str(value))
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    return (w, h) if w > 0 and h > 0 else None


def _translator(opts):
    # The portable converter runs outside the Qt process.
    lang = opts.get("lang") or ("en" if os.environ.get("USRS_UI_LANG") == "en" else "fr")
    return (lambda fr, en: en) if lang == "en" else (lambda fr, en: fr)


def _export_size(model, scale, opts, default, log, *, unshuffle_mod=False, align=1, minimum=0,
                 traced_factor=1, force_static=False):
    """Return (width, height, fixed), whether requested or required by input packing."""
    from math import lcm
    from torch.nn import PixelUnshuffle

    tr = _translator(opts)
    factors = [m.downscale_factor for m in model.modules()
               if isinstance(m, PixelUnshuffle)
               or (type(m).__name__ == "PixelUnshuffle" and hasattr(m, "downscale_factor"))]
    # A few architectures use functional pixel_unshuffle and store its factor or flag.
    for name in ("unshuffle", "start_unshuffle", "shuffle_factor"):
        factor = getattr(model, name, None)
        if type(factor) is int and factor > 1:
            factors.append(factor)
    if getattr(model, "unshuffle", None) is True:  # DUAL Light
        factors.append(2)
    if scale < 3 and (unshuffle_mod or getattr(model, "unshuffle_mod", False) is True):
        factors.append(4 // scale)
    multiple = lcm(traced_factor, *factors)
    size = _parse_size(opts.get("onnx_size"))
    if size and any(d % multiple for d in size):
        raise ValueError(tr(f"Les dimensions ONNX doivent être multiples de {multiple} pour le pixel-unshuffle.",
                            f"ONNX dimensions must be multiples of {multiple} for pixel-unshuffle."))
    fixed = bool(size or opts.get("static_shape") or multiple > 1 or force_static)
    if not fixed:
        return default[0], default[1], False
    if size is None:
        # Keep the automatic tile small. Round up for the model's alignment, where known.
        step = lcm(8, multiple, align or 1)
        size = ((max(64, minimum) + step - 1) // step * step,) * 2
    w, h = size
    if multiple > 1:
        log(tr(f"   Pixel-unshuffle détecté, export ONNX statique en {w}x{h}.",
               f"   Pixel-unshuffle detected, exporting static ONNX at {w}x{h}."))
    else:
        log(tr(f"   Taille d'entrée ONNX fixe de {w}x{h}.", f"   Fixed ONNX input size of {w}x{h}."))
    return w, h, True


def _export_graph(model, inputs, path, precision, opts, **export_kwargs):
    import torch
    if precision != "fp16":
        torch.onnx.export(model, inputs, path, **export_kwargs)
        return

    # Trace in FP32, then convert the graph, including when CUDA is unavailable.
    from io import BytesIO
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    buf = BytesIO()
    torch.onnx.export(model, inputs, buf, **export_kwargs)
    graph = onnx.load_model_from_string(buf.getvalue())
    graph = convert_float_to_float16(graph, keep_io_types=opts.get("keep_io_types", True))
    # The converter appends Cast nodes; ONNX consumers require dependency order.
    OnnxModel(graph).topological_sort()
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def _check_fp16_output(output, log, tr):
    import numpy as np
    data = np.asarray(output, dtype=np.float32)
    if not np.isfinite(data).all():
        reason = tr("valeurs NaN ou infinies", "NaN or infinite values")
    elif not np.any(data):
        reason = tr("sortie entièrement nulle", "all-zero output")
    else:
        spatial = (-2, -1) if data.ndim >= 3 else None
        if not np.all(np.ptp(data, axis=spatial) <= 1e-4):
            return
        reason = tr("sortie presque constante", "nearly constant output")
    log(tr(f"   ⚠ Test FP16, {reason}. Certaines architectures débordent en FP16. "
           "Utilisez FP32 ou BF16.",
           f"   ⚠ FP16 test found {reason}. Some architectures overflow in FP16. "
           "Use FP32 or BF16."))


def _check_onnx(path, shapes, precision, opts, log, *, alternate=None):
    """Check the saved graph with textured inputs, honoring its actual input names/dtypes."""
    tr = _translator(opts)
    fp16 = precision == "fp16"
    if not fp16 and alternate is None:
        return
    try:
        import numpy as np
        import onnxruntime as ort
        import torch

        so = ort.SessionOptions()
        so.log_severity_level = 4
        so.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if fp16 and torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        sess = ort.InferenceSession(path, so, providers=providers)
        rng = np.random.default_rng(0)

        def run(sizes):
            feeds = {}
            for inp in sess.get_inputs():
                shape = next(iter(sizes.values())) if len(sizes) == 1 else sizes[inp.name]
                dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
                feeds[inp.name] = rng.random(shape, dtype=np.float32).astype(dtype, copy=False)
            return sess.run(None, feeds)[0]

        if alternate is None:
            output = run(shapes)
        else:
            try:
                output = run(alternate)
                log(tr("   ✓ ONNX dynamique vérifié à une autre taille.",
                       "   ✓ Dynamic ONNX verified at a different size."))
            except Exception:
                log(tr("   ⚠ L’ONNX dynamique refuse une autre taille. Ré-exportez à une taille fixe "
                       "égale à la résolution d’entrée réelle.",
                       "   ⚠ Dynamic ONNX rejected a different size. Re-export with a fixed size "
                       "matching the actual input resolution."))
                if not fp16:
                    return
                output = run(shapes)
        if fp16:
            _check_fp16_output(output, log, tr)
    except Exception as e:
        if fp16:
            log(tr(f"   ⚠ Test d’inférence FP16 indisponible ({e}).",
                   f"   ⚠ FP16 inference check unavailable ({e})."))


def _cast_state(state, precision):
    """Return a state dict with floating tensors cast to the requested precision."""
    import torch
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    if dtype is None:
        return state
    # RD3 reconstructs its fixed resize from these coefficients, which need FP32.
    keep_fp32 = {"MetaFDATRD3", "pre.MetaResize"} if "MetaFDATRD3" in state else set()
    return {k: (v.to(dtype) if k not in keep_fp32 and v.is_floating_point() else v)
            for k, v in state.items()}


def _build_model(pth, state, opts, log):
    """Load a torch nn.Module for ONNX export. Tries spandrel (≈100 architectures);
    falls back to the engine/custom loaders. Returns the model, scale and export hints."""
    import torch
    # 1) spandrel — broad architecture coverage (auto-detect from the checkpoint)
    try:
        if "MetaFDATRD3" in state or "groups.0.blocks.2.attn.dictionary" in state:
            # FDAT-RD/RD3 have a dedicated loader (and RD3 has export preparation).
            raise RuntimeError("FDAT-RD / RD3")
        from spandrel import ModelLoader
        try:
            import spandrel_extra_arches
            spandrel_extra_arches.install()
        except Exception:
            pass
        desc = ModelLoader().load_from_file(pth)
        model = desc.model.eval()
        scale = int(getattr(desc, "scale", 1) or 1)
        arch_name = getattr(getattr(desc, "architecture", None), "name", "?")
        log(f"   arch (spandrel) : {arch_name}  scale={scale}x")
        req = desc.size_requirements
        return model, scale, {"align": req.multiple_of, "minimum": req.minimum}
    except Exception as e:
        log(tr(
            f"   spandrel n'a pas reconnu l'architecture ({type(e).__name__}) — essai des archs traiNNer récentes (HEART, NERVE, WireSR, FDAT-RD, MoTSR, WSR, DUAL)…",
            f"   spandrel did not recognize the architecture ({type(e).__name__}) — trying recent traiNNer architectures (HEART, NERVE, WireSR, FDAT-RD, MoTSR, WSR, DUAL)…",
        ))

    # 1b) HEART / NERVE (traiNNer-redux master) — hyperparams read from the weights
    try:
        import sys as _sys
        from src.core import arch_infer
        arch = arch_infer.detect(state)
        if arch in arch_infer.SEQUENCE_ARCHS:
            log(_translator(opts)(
                f"   {arch} est un modèle vidéo — exporté par l'export séquence.",
                f"   {arch} is a video model — exported via sequence export.",
            ))
            return None, 1, {}
        if arch:
            from src.core import engine_paths as _ep
            _tr = _ep.redux_path()
            if os.path.isdir(_tr) and _tr not in _sys.path:
                _sys.path.insert(0, _tr)
            model, scale, kw = arch_infer.build(arch, state)
            log(f"   arch (traiNNer) : {arch.upper()}  scale={scale}x")
            if arch == "fdat_rd3":
                return model.eval(), scale, {"align": model.input_alignment, "force_static": True}
            return model.eval(), scale, {"unshuffle_mod": kw.get("unshuffle_mod", False),
                                         "align": getattr(model, "pad", 1) or 1}
    except Exception as e:
        log(tr(f"   HEART/NERVE : construction impossible ({e})", f"   HEART/NERVE: could not build the model ({e})"))

    # 2) fallback — bundled GFISRv2 custom arch
    try:
        import re, sys as _sys
        arch_dir = opts.get("arch_dir") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core", "custom_archs")
        if arch_dir not in _sys.path:
            _sys.path.insert(0, arch_dir)
        from gfisrv2_arch import GFISRV2
        dim = 48
        for k in ("in_to_dim.weight", "in_to_dim.1.weight"):
            if k in state:
                dim = int(state[k].shape[0]); break
        body = [int(k.split(".")[1]) for k in state
                if re.fullmatch(r"gfisr_body\.\d+\.(weight|bias)", k)]
        nb = min(body) if body else 24
        sc = 1
        if "upscale.MetaUpsample" in state:
            try:
                sc = int(state["upscale.MetaUpsample"][2].item())
            except Exception:
                pass
        uk = [k for k in state if k.startswith("upscale.")]
        ups = "pixelshuffle" if any("conv_last" in k for k in uk) else "dysample"
        if "upscale.MetaUpsample" in state:
            try:  # [version, method index, scale, ...] — the method actually trained
                import gfisrv2_arch as _g
                ups = list(_g.SampleMods.__args__)[int(state["upscale.MetaUpsample"][1].item())]
            except Exception:
                pass
        log(f"   arch (custom) : GFISRv2 dim={dim} n_blocks={nb} scale={sc}x upsampler={ups}")
        m = GFISRV2(dim=dim, n_blocks=nb, mid_dim=32, scale=sc, upsampler=ups)
        m.load_state_dict(state, strict=True); m.eval()
        return m, sc, {}
    except Exception as e:
        log(_translator(opts)(
            f"   ❌ Construction du modèle impossible : {e}",
            f"   ❌ Could not build the model: {e}",
        ))
        return None, 1, {}


def _sequence_arch(state):
    """Video arch name (tscunet, temporalspan(v2), tfdat, tfdatv2, motsr) or None."""
    try:
        from src.core import quick_upscale as qu
        a = qu.detect_arch_from_state(state)
        return a if a in qu._SEQUENCE_ARCHS else None
    except Exception:
        return None


def _check_fp16_weights(path, cast, opts, log):
    """PTH and SafeTensors serialize the same tensors, so one forward checks both."""
    import torch
    tr = _translator(opts)
    try:
        arch = _sequence_arch(cast)
        if arch:
            from src.core import quick_upscale as qu
            model, clip = qu._build_sequence_model(arch, cast, 0, log)
            scale, hints = getattr(model, "upscale", 1), {"align": getattr(model, "align", 1)}
        else:
            model, scale, hints = _build_model(path, cast, opts, log)
            clip = None
        if model is None:
            raise ValueError(tr("architecture non reconnue", "unknown architecture"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.eval().to(device=device, dtype=torch.float16)
        # Apply the architecture's minimum/alignment even if no ONNX was requested.
        w, h, _ = _export_size(model, scale, {"static_shape": True}, (64, 64), lambda _: None, **hints)
        if clip and arch != "motsr":
            model, channels = _ClipStack.make(model, clip), clip * 3
        else:
            channels = 3
        gen = torch.Generator(device="cpu").manual_seed(0)
        x = torch.rand((1, channels, h, w), generator=gen).to(device=device, dtype=torch.float16)
        with torch.inference_mode():
            output = model.image_only(x) if arch == "motsr" else model(x)
        _check_fp16_output(output.float().cpu().numpy(), log, tr)
    except Exception as e:
        log(tr(f"   ⚠ Test d’inférence des poids FP16 indisponible ({e}).",
               f"   ⚠ FP16 weights inference check unavailable ({e})."))


class _ClipStack:
    """Wraps a (B,T,C,H,W) video model behind the vs-mlrt / VapourKit layout:
    one input (1, T*3, H, W), frames stacked on channels, centre frame out."""

    @staticmethod
    def make(model, clip_size):
        import torch

        class ClipStack(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, x):
                b, tc, h, w = x.shape
                return self.model(x.reshape(b, clip_size, tc // clip_size, h, w))

        return ClipStack().eval()


def _export_sequence_onnx(arch, state, base, out_dir, opts, precision, opset, log) -> bool:
    """ONNX export of the video archs.
    MoTSR: the author's two graphs (tools/export_onnx.py) — `seed` (image_only, first
    frame of each scene) and `recurrent` (7 inputs: older_lr, older_hr, previous_lr,
    previous_hr, current_lr, next_lr, later_lr).
    Others: one graph, input (1, T*3, H, W) like the official bndl / VapourKit files."""
    import torch
    from src.core import quick_upscale as qu
    model, clip = qu._build_sequence_model(arch, state, 0, log)
    model = model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prec = "fp32" if precision == "bf16" else precision
    if prec != precision:
        log(_translator(opts)(
            f"   ⚠ {precision.upper()} impossible ici — export en FP32.",
            f"   ⚠ {precision.upper()} unavailable here — exporting in FP32.",
        ))
    model = model.to(device=dev, dtype=torch.float32)
    # Not a multiple of 16 on purpose: traces the arch's own reflect-pad branch, so the
    # dynamic graph also accepts sizes that need padding.
    w, h, fixed = _export_size(model, getattr(model, "upscale", 1), opts, (76, 68), log,
                               align=getattr(model, "align", 1))
    sfx = ("_fp16" if prec == "fp16" else "") + (f"_{w}x{h}" if fixed else "")
    dyn = not fixed

    with torch.no_grad():
        if arch == "motsr":
            lr = torch.rand(1, 3, h, w, device=dev)
            hr = model.image_only(lr)

            class Seed(torch.nn.Module):
                def __init__(s):
                    super().__init__(); s.m = model

                def forward(s, frame):
                    return s.m.image_only(frame)

            class Recurrent(torch.nn.Module):
                def __init__(s):
                    super().__init__(); s.m = model

                def forward(s, a, b, c, d, e, f, g):
                    return s.m.forward_step(a, b, c, d, e, f, g)

            seed_p = os.path.join(out_dir, f"{base}{sfx}_seed.onnx")
            rec_p = os.path.join(out_dir, f"{base}{sfx}_recurrent.onnx")
            kw = dict(opset_version=max(opset, 17), dynamo=False)
            _export_graph(Seed(), lr, seed_p, prec, opts, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {2: "height", 3: "width"},
                                        "output": {2: "out_height", 3: "out_width"}} if dyn else None, **kw)
            if prec == "fp16":
                _check_onnx(seed_p, {"input": tuple(lr.shape)}, prec, opts, log)
            names = ["older_lr", "older_hr", "previous_lr", "previous_hr", "current_lr", "next_lr", "later_lr"]
            axes = {n: {2: "hr_height" if i in (1, 3) else "lr_height",
                        3: "hr_width" if i in (1, 3) else "lr_width"} for i, n in enumerate(names)}
            axes["output"] = {2: "out_height", 3: "out_width"}
            frames = (lr, hr, lr, hr, lr, lr, lr)
            _export_graph(Recurrent(), frames, rec_p, prec, opts, input_names=names,
                          output_names=["output"], dynamic_axes=axes if dyn else None, **kw)
            t = _translator(opts)
            log(t(
                f"  ✅ {os.path.basename(seed_p)}  (1re frame de chaque scène)",
                f"  ✅ {os.path.basename(seed_p)}  (1st frame of each scene)",
            ))
            log(t(
                f"  ✅ {os.path.basename(rec_p)}  (7 entrées : older/previous LR+HR sortie, current, next, later)",
                f"  ✅ {os.path.basename(rec_p)}  (7 inputs: older/previous LR+HR output, current, next, later)",
            ))
            shapes = {n: tuple(f.shape) for n, f in zip(names, frames)}
            sy, sx = hr.shape[-2] // h, hr.shape[-1] // w
            alternate = {n: (1, 3, 72 * sy, 96 * sx) if "_hr" in n else (1, 3, 72, 96)
                         for n in names} if dyn else None
            _check_onnx(rec_p, shapes, prec, opts, log, alternate=alternate)
            return True
        wrap = _ClipStack.make(model, clip)
        dummy = torch.rand(1, clip * 3, h, w, device=dev)
        p = os.path.join(out_dir, f"{base}_1x{clip * 3}x{'HxW_dyn' if dyn else f'{h}x{w}'}{sfx}.onnx")
        _export_graph(wrap, dummy, p, prec, opts, opset_version=opset, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "height", 3: "width"},
                                    "output": {2: "out_height", 3: "out_width"}} if dyn else None)
        log(_translator(opts)(
            f"  ✅ {os.path.basename(p)}  (entrée 1x{clip * 3}xHxW = {clip} frames empilées, "
            f"sortie = frame centrale — format vs-mlrt / VapourKit)",
            f"  ✅ {os.path.basename(p)}  (input 1x{clip * 3}xHxW = {clip} stacked frames, "
            f"output = center frame — vs-mlrt / VapourKit format)",
        ))
        _check_onnx(p, {"input": tuple(dummy.shape)}, prec, opts, log,
                    alternate={"input": (1, clip * 3, 96, 128)} if dyn else None)
    return True


def _export_image_onnx(model, scale, hints, base, out_dir, opts, precision, opset, log):
    import torch
    from torch.overrides import TorchFunctionMode

    tr = _translator(opts)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device=dev, dtype=torch.float32)
    if precision == "bf16":
        log(tr("   ⚠ L’exporteur ONNX utilise FP32 pour ce choix BF16.",
               "   ⚠ The ONNX exporter uses FP32 for this BF16 selection."))
        precision = "fp32"
    w, h, fixed = _export_size(model, scale, opts, (64, 64), log, **hints)
    freeze_for_export = getattr(model, "freeze_for_export", None)
    if freeze_for_export is not None:
        freeze_for_export()
    axes = {"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "out_h", 3: "out_w"}}

    class FunctionalUnshuffle(Exception):
        pass

    class DetectUnshuffle(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.pixel_unshuffle:
                factor = args[1] if len(args) > 1 else kwargs["downscale_factor"]
                if factor > 1 and (not fixed or w % factor or h % factor):
                    raise FunctionalUnshuffle(factor)
            return func(*args, **kwargs)

    def export(fixed_shape):
        suffix = "_fp16" if precision == "fp16" else ""
        if fixed_shape:
            suffix += f"_{w}x{h}"
        path = os.path.join(out_dir, f"{base}{suffix}.onnx")
        # no_grad: autograd retained ~25 GB at 960x540 on FDAT, vs ~3 GB without it.
        with torch.no_grad():
            dummy = torch.randn(1, 3, h, w, device=dev)
            _export_graph(model, dummy, path, precision, opts, opset_version=opset, dynamo=False,
                          input_names=["input"], output_names=["output"], dynamic_axes=None if fixed_shape else axes)
            if fixed_shape:
                import onnx

                exported = onnx.load(path, load_external_data=False)
                if len(exported.graph.output) == 1:
                    dims = exported.graph.output[0].type.tensor_type.shape.dim
                    if any(not dim.HasField("dim_value") for dim in dims):
                        # A traced crop (for example SPANF3) can leave symbolic output
                        # axes even with fixed input. ORT CUDA Graph needs both fixed.
                        actual_shape = model(dummy).shape
                        for dim, size in zip(dims, actual_shape, strict=True):
                            dim.dim_value = int(size)
                        onnx.save_model(exported, path)
        return path

    try:
        if _parse_size(opts.get("onnx_size")):
            path = export(fixed)
        else:
            # Some PyTorch versions can export the functional op dynamically.
            # Detect it before ONNX serialization so we still default to static H/W.
            with DetectUnshuffle():
                path = export(fixed)
    except FunctionalUnshuffle as e:
        w, h, fixed = _export_size(model, scale, opts, (64, 64), log, traced_factor=int(e.args[0]), **hints)
        path = export(fixed)
    except torch.onnx.errors.SymbolicValueError as e:
        if fixed or "pixel_unshuffle" not in str(e):
            raise
        # A functional pixel_unshuffle may leave no module or factor on the model.
        log(tr(f"   Pixel-unshuffle détecté au traçage, export ONNX statique en {w}x{h}.",
               f"   Pixel-unshuffle detected during tracing, exporting static ONNX at {w}x{h}."))
        fixed = True
        path = export(fixed)
    log(f"  ✅ {os.path.basename(path)}")
    _check_onnx(path, {"input": (1, 3, h, w)}, precision, opts, log,
                alternate={"input": (1, 3, 72, 96)} if not fixed else None)


def convert(pth: str, out_dir: str, opts: dict, log=None) -> bool:
    """Convert `pth` to the formats enabled in `opts`. Returns True on overall success.

    Precision model: fp16/bf16 are NOT separate outputs — they are the *precision*
    applied to every selected format. So:
        pth/onnx/safetensors/ncnn/trt selected, nothing else → FP32
        + fp16 → that format in FP16   ·   + bf16 → that format in BF16
    opts keys (bool): pth, onnx, safetensors, ncnn, trt, fp16, bf16, tf32
    opts: opset (int), onnx_size (WxH), static_shape (bool), keep_io_types (bool), lang (str)
    """
    def _log(m):
        if log:
            log(m)

    if not os.path.isfile(pth):
        _log(tr("❌ Modèle source introuvable.", "❌ Source model not found."))
        return False
    if str(opts.get("onnx_size") or "").strip() and not _parse_size(opts.get("onnx_size")):
        raw = opts['onnx_size']
        _log(_translator(opts)(f"❌ Taille ONNX « {raw} » invalide. Saisissez par exemple 960x544.",
                              f"❌ Invalid ONNX size “{raw}”. Enter a size such as 960x544."))
        return False
    os.makedirs(out_dir, exist_ok=True)

    try:
        import torch
    except ImportError:
        # Portable exe: no torch in-process — run this same module in the engine venv.
        return _convert_in_venv(pth, out_dir, opts, _log)

    # Precision (fp16 wins over bf16 if both ticked) + suffix.
    precision = "fp16" if opts.get("fp16") else ("bf16" if opts.get("bf16") else "fp32")
    psfx = "" if precision == "fp32" else f"_{precision}"
    # Real output formats (fp16/bf16 are precision flags, not formats).
    reals = [f for f in ("pth", "safetensors", "onnx", "ncnn", "trt") if opts.get(f)]
    if not reals:
        reals = ["pth"]
    _log(tr(
        f"Précision : {precision.upper()}  ·  Formats : {', '.join(reals)}",
        f"Precision: {precision.upper()}  ·  Formats: {', '.join(reals)}",
    ))

    # TF32 = faster matmul on Ampere+ during the conversion compute (not a storage dtype).
    try:
        _tf32 = bool(opts.get("tf32"))
        torch.backends.cuda.matmul.allow_tf32 = _tf32
        torch.backends.cudnn.allow_tf32 = _tf32
        if _tf32:
            _log(tr("TF32 activé (accélère le calcul de conversion sur RTX 3000+).", "TF32 enabled (speeds up conversion on RTX 3000+)."))
    except Exception:
        pass

    _log(tr(f"Chargement : {os.path.basename(pth)}", f"Loading: {os.path.basename(pth)}"))
    try:
        state = _load_state(pth)
    except Exception as e:
        _log(tr(f"❌ Chargement échoué : {e}", f"❌ Loading failed: {e}"))
        return False
    if not isinstance(state, dict):
        _log(tr("❌ state_dict introuvable.", "❌ state_dict not found."))
        return False

    base = os.path.splitext(os.path.basename(pth))[0]
    ok = True
    cast = _cast_state(state, precision)
    _src = os.path.normcase(os.path.abspath(pth))
    weights_path = None

    def _dest(name):
        """Output path; never the source file itself (same folder + same format + FP32
        gave the same name, and the save replaced the original)."""
        p = os.path.join(out_dir, name)
        if os.path.normcase(os.path.abspath(p)) == _src:
            stem, ext = os.path.splitext(name)
            p = os.path.join(out_dir, f"{stem}_converted{ext}")
        return p

    # ── weight-only formats ──
    if "pth" in reals:
        _log(tr(f"→ Sauvegarde PTH ({precision})…", f"→ Saving PTH ({precision})…"))
        try:
            _p = _dest(f"{base}{psfx}.pth")
            torch.save(cast, _p)
            weights_path = _p
            _log(f"  ✅ {os.path.basename(_p)}")
        except Exception as e:
            ok = False; _log(f"  ❌ {e}")

    if "safetensors" in reals:
        _log(tr(f"→ Sauvegarde SafeTensors ({precision})…", f"→ Saving SafeTensors ({precision})…"))
        try:
            from safetensors.torch import save_file
            # .clone() detaches from any mmap of the source (Windows os error 1224);
            # keep the chosen precision (don't force float()).
            safe = {k: v.contiguous().clone() for k, v in cast.items()}
            _p = _dest(f"{base}{psfx}.safetensors")
            save_file(safe, _p)
            weights_path = _p
            _log(f"  ✅ {os.path.basename(_p)}")
        except Exception as e:
            ok = False; _log(f"  ❌ {e}")

    if precision == "fp16" and weights_path:
        _check_fp16_weights(weights_path, cast, opts, _log)

    # ── graph formats (ONNX → NCNN/TRT) ──
    if any(f in reals for f in ("onnx", "ncnn", "trt")):
        opset = int(opts.get("opset", 17))
        _log(f"→ Export ONNX (opset {opset})…")
        seq = _sequence_arch(state)
        try:
            if seq:
                _log(tr(f"   arch vidéo : {seq}", f"   Video architecture: {seq}"))
                ok = _export_sequence_onnx(seq, state, base, out_dir, opts, precision, opset, _log) and ok
            else:
                model, scale, hints = _build_model(pth, state, opts, _log)
                if model is None:
                    ok = False
                else:
                    _export_image_onnx(model, scale, hints, base, out_dir, opts, precision, opset, _log)
        except Exception as e:
            ok = False
            import traceback
            _log(f"  ❌ ONNX: {e}")
            _log(traceback.format_exc()[-400:])
        if "ncnn" in reals:
            _log(tr(
                "⚠ NCNN : aucun fichier .param/.bin généré ici — convertir le .onnx "
                "ci-dessus avec onnx2ncnn (outil externe, non inclus).",
                "⚠ NCNN: no .param/.bin file generated here. Convert the .onnx above with onnx2ncnn (external tool, not included).",
            ))
        if "trt" in reals:
            _log(tr(
                "⚠ TensorRT : aucun fichier .engine généré ici — convertir le .onnx "
                "ci-dessus avec trtexec --onnx=model.onnx --saveEngine=model.trt "
                "(SDK TensorRT requis, non inclus).",
                "⚠ TensorRT: no .engine file generated here. Convert the .onnx above with trtexec --onnx=model.onnx --saveEngine=model.trt (TensorRT SDK required, not included).",
            ))

    # Was logged unconditionally regardless of `ok` — a failed export (e.g. ONNX
    # exception above) still showed "✅ Conversion terminée." right under the ❌ error
    # (2026-09-17 fix).
    if ok:
        _log(tr("✅ Conversion terminée.", "✅ Conversion complete."))
    else:
        _log(tr("❌ Conversion terminée avec des erreurs (voir ci-dessus).", "❌ Conversion completed with errors (see above)."))
    return ok


def _convert_in_venv(pth, out_dir, opts, log) -> bool:
    """Run convert() in the engine venv (the portable GUI has no torch) and stream its log."""
    import json
    import subprocess
    import tempfile
    try:
        from src.core import engine_paths as ep
        py = ep.resolve_engine_python(ep.redux_path())
    except Exception as e:
        log(tr(
            f"❌ PyTorch indisponible et moteur introuvable ({e}). Installez le moteur traiNNer-redux.",
            f"❌ PyTorch unavailable and engine not found ({e}). Install the traiNNer-redux engine.",
        ))
        return False
    if not py or not os.path.isfile(py):
        log(tr(
            "❌ PyTorch indisponible : installez le moteur traiNNer-redux (onglet Paramètres).",
            "❌ PyTorch unavailable: install the traiNNer-redux engine from Settings.",
        ))
        return False
    with tempfile.TemporaryDirectory(prefix="usrs_conv_") as td:
        args = os.path.join(td, "args.json")
        with open(args, "w", encoding="utf-8") as f:
            json.dump({"pth": pth, "out_dir": out_dir, "opts": opts}, f)
        proc = subprocess.Popen([py, os.path.abspath(__file__), args], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        result = False
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("RESULT "):
                result = line[7:].strip() == "1"
            elif line.strip() and "Warning" not in line and not line.startswith("  warnings.warn"):
                log(line)
        proc.wait()
        return result and proc.returncode == 0


if __name__ == "__main__":
    import json
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _here = os.path.dirname(os.path.abspath(__file__))
    # Append (never prepend): in the portable build the folder holding src/ is
    # PyInstaller's _internal/, whose own extension modules would shadow the venv's.
    for _p in (_here, os.path.dirname(os.path.dirname(_here))):
        if _p not in sys.path:
            sys.path.append(_p)
    with open(sys.argv[1], encoding="utf-8") as _f:
        _a = json.load(_f)
    try:
        from src.core import engine_paths as _ep
        _r = _ep.redux_path()
        if os.path.isdir(_r) and _r not in sys.path:
            sys.path.append(_r)
    except Exception:
        pass
    _ok = convert(_a["pth"], _a["out_dir"], _a["opts"], log=lambda m: print(m, flush=True))
    print("RESULT " + ("1" if _ok else "0"), flush=True)
