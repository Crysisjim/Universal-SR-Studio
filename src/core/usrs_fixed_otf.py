"""Fixed OTF tensor pipeline shared by the training engines and the CPU preview.

This file also runs loose in the engine venv, without importing the Studio GUI.
"""

import json
import math
import os
from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def load_profile():
    # An app launch passes its own snapshot to the parent and spawned workers.
    # A direct engine launch can read the sidecar next to train.py.
    snapshot = os.environ.get("USRS_FIXED_OTF_PROFILE")
    if snapshot is not None:
        return json.loads(snapshot) if snapshot else None
    sidecar = Path(__file__).resolve().parents[2] / "_usr_studio_fixed_otf.json"
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


@lru_cache(maxsize=2)
def _degradations(engine):
    package = "traiNNer" if engine == "redux" else "neosr"
    return import_module(package + ".data.degradations")


@lru_cache(maxsize=32)
def _kernel(engine, size, kind, sigma):
    if kind == "pulse":
        kernel = np.zeros((21, 21), dtype=np.float32)
        kernel[10, 10] = 1
        return torch.from_numpy(kernel)
    ops = _degradations(engine)
    if kind == "sinc":
        return torch.from_numpy(ops.circular_lowpass_kernel(sigma, size, pad_to=21).astype(np.float32))
    iso = kind.endswith("_iso") or kind == "iso"
    if kind.startswith("plateau"):
        kernel = ops.bivariate_plateau(size, sigma, sigma, 0.0, 1.0, isotropic=iso)
    elif kind.startswith("generalized"):
        gaussian = ops.bivariate_generalized_gaussian if engine == "redux" else ops.bivariate_generalized_Gaussian
        kernel = gaussian(size, sigma, sigma, 0.0, 1.0, isotropic=iso)
    else:
        gaussian = ops.bivariate_gaussian if engine == "redux" else ops.bivariate_Gaussian
        kernel = gaussian(size, sigma, sigma, 0.0, isotropic=iso)
    pad = (21 - size) // 2
    return torch.from_numpy(np.pad(kernel, pad).astype(np.float32))


def _sample(gt, path, profile):
    engine = profile["engine"]

    def blur(stage):
        return _kernel(engine, stage["size"], stage["kernel"], stage["sigma"]) if stage["blur"] else pulse

    pulse = _kernel(engine, 21, "pulse", 0)
    final = profile["final"]
    return {
        "gt": gt,
        "gt_path": path,
        "kernel1": blur(profile["stage1"]),
        "kernel2": blur(profile["stage2"]),
        "sinc_kernel": _kernel(engine, final["size"], "sinc", final["omega_c"]) if final["sinc"] else pulse,
    }


def redux_sample(image, path, profile, scale, gt_size):
    from traiNNer.utils.img_util import img2rgb, img2tensor

    size = math.ceil((gt_size + 32) / scale) * scale
    w, h = max(size, image.width), max(size, image.height)
    if (w, h) != (image.width, image.height):
        image = image.embed(0, 0, w, h)
    image = image.crop((w - size) // 2, (h - size) // 2, size, size)
    gt = img2tensor(img2rgb(image.numpy()), from_bgr=False, float32=True)
    return _sample(gt, path, profile)


def neosr_sample(image, path, profile, scale, patch_size, color):
    import cv2
    from neosr.utils import img2tensor

    size = max(math.ceil(512 / scale), patch_size) * scale
    h, w = image.shape[:2]
    if h < size or w < size:
        image = cv2.copyMakeBorder(image, 0, max(0, size - h), 0, max(0, size - w), cv2.BORDER_REFLECT_101)
    h, w = image.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    gt = img2tensor(image[top:top + size, left:left + size], bgr2rgb=True, float32=True, color=color)
    return _sample(gt, path, profile)


def _lanczos(out, size):
    # NeoSR has no Lanczos interpolation. Apply a separable Lanczos-3 low-pass
    # before bicubic interpolation, as in Redux's tensor resize.
    b, c, h, w = out.shape
    tensor = out.reshape(b * c, 1, h, w)
    for axis, (old, new) in enumerate(zip((h, w), size)):
        if new >= old:
            continue
        ratio = new / old
        radius = math.ceil(3 / ratio) - 1
        x = (torch.arange(-radius, radius + 1, device=out.device, dtype=torch.float64) * ratio).float()
        weights = torch.sinc(x) * torch.sinc(x / 3)
        weights = (weights / weights.sum()).to(out.dtype)
        pad = (0, 0, radius, radius) if axis == 0 else (radius, radius, 0, 0)
        kernel = weights.view(1, 1, -1, 1) if axis == 0 else weights.view(1, 1, 1, -1)
        tensor = F.conv2d(F.pad(tensor, pad, "reflect" if radius < old else "replicate"), kernel)
    return F.interpolate(tensor.reshape(b, c, h, w), size=size, mode="bicubic", align_corners=False).clamp(0, 1)


def _filter(out, kernel, filter2d):
    # The engines' 21x21 kernels use reflection padding, which needs >10 px.
    h, w = out.shape[-2:]
    pad_h, pad_w = max(0, 11 - h), max(0, 11 - w)
    if pad_h or pad_w:
        out = F.pad(out, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
    return filter2d(out.contiguous(), kernel)[..., pad_h:pad_h + h, pad_w:pad_w + w]


def _jpeg(out, quality, jpeger):
    # DiffJPEG mutates the quality tensor. Each image gets the selected value.
    # Its native color conversion expects three channels.
    channels = out.size(1)
    if channels == 1:
        out = out.expand(-1, 3, -1, -1)
    return jpeger(out.clamp(0, 1), quality=out.new_full((out.size(0),), quality))[:, :channels]


def _noise(out, stage, ops):
    strength, gray = stage["strength"], stage["gray"]
    if stage["noise_type"] == "poisson":
        return ops.add_poisson_noise_pt(out, scale=strength, gray_noise=int(gray and out.size(1) == 3))
    # Draw exactly the selected pattern, with an independent mono field per image.
    shape = (out.size(0), 1 if gray else out.size(1), *out.shape[-2:])
    delta = torch.randn(shape, device=out.device, dtype=out.dtype) * strength / 255.0
    return (out + delta).clamp(0, 1)


def _center_pair(gt, lq, scale, patch_size):
    if patch_size is None:
        return gt, lq
    h, w = lq.shape[-2:]
    if min(h, w) < patch_size:
        raise ValueError(f"Patch LQ trop grand / LQ patch too large ({patch_size} > {min(h, w)})")
    top, left = (h - patch_size) // 2, (w - patch_size) // 2
    gt = gt[..., top * scale:(top + patch_size) * scale, left * scale:(left + patch_size) * scale]
    lq = lq[..., top:top + patch_size, left:left + patch_size]
    return gt, lq


@torch.no_grad()
def synthesize(data, profile, scale, patch_size, jpeger, custom_degrade=None, trace=None):
    """Produce the pair using the same path in the engine and the CPU preview."""
    engine = profile["engine"]
    redux = engine == "redux"
    ops = _degradations(engine)
    if redux:
        from traiNNer.utils.img_process_util import USMSharp, filter2d
    else:
        from neosr.utils.diffjpeg import filter2D as filter2d

    def record(name, *values):
        if trace is not None:
            trace.append((name, *values))

    def resize(out, size, mode):
        if mode == "lanczos" and (not redux or min(size) <= 3):
            return _lanczos(out, size)
        if redux:
            return ops.resize_pt(out, size=size, mode=mode)
        return F.interpolate(out, size=size, mode=mode)

    gt = out = data["gt"]
    h, w = gt.shape[-2:]
    target = (max(1, h // scale), max(1, w // scale))
    if profile.get("usm"):
        radius = profile["usm_radius"]
        sharpen = USMSharp(radius).to(out.device)
        pad_h, pad_w = max(0, radius // 2 + 1 - h), max(0, radius // 2 + 1 - w)
        if pad_h or pad_w:
            out = F.pad(out, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
        out = sharpen(out)[..., pad_h:pad_h + h, pad_w:pad_w + w]
        record("usm", radius)
    if profile.get("thicklines"):
        from traiNNer.models.realesrgan_model import ThickLines

        out = ThickLines()(out)
        record("thicklines")

    for number in (1, 2):
        stage = profile[f"stage{number}"]
        if stage["blur"]:
            out = _filter(out, data[f"kernel{number}"], filter2d)
            record("blur", number, stage["kernel"], stage["size"], stage["sigma"])
        if stage["resize"]:
            factor, mode = stage["factor"], stage["mode"]
            base = (h, w) if number == 1 else (h / scale, w / scale)
            round_size = round if redux and number == 1 else int
            size = tuple(max(1, round_size(side * factor)) for side in base)
            if number == 1 and not redux and min(side * factor for side in base) >= 1 and mode != "lanczos":
                out = F.interpolate(out, scale_factor=factor, mode=mode)
            else:
                out = resize(out, size, mode)
            record("resize", number, factor, mode, out.size(-1), out.size(-2))
        if stage["noise"] and stage["strength"]:
            out = _noise(out, stage, ops)
            record("noise", number, stage["noise_type"], stage["strength"], stage["gray"])
        if number == 1 and stage["jpeg"]:
            out = _jpeg(out, stage["quality"], jpeger)
            record("jpeg", 1, stage["quality"])

    final = profile["final"]
    if stage["jpeg"] and final["jpeg_before_resize"]:
        out = _jpeg(out, stage["quality"], jpeger)
        record("jpeg", 2, stage["quality"])
    out = resize(out, target, final["mode"])
    record("final", final["mode"], target[1], target[0])
    if final["sinc"]:
        out = _filter(out, data["sinc_kernel"], filter2d)
        record("sinc", final["size"], final["omega_c"])
    if stage["jpeg"] and not final["jpeg_before_resize"]:
        out = _jpeg(out, stage["quality"], jpeger)
        record("jpeg", 2, stage["quality"])

    gt, out = _center_pair(gt, (out * 255.0).round().clamp(0, 255) / 255.0, scale, patch_size)
    if profile["custom"]:
        if custom_degrade is None:
            package = "traiNNer" if redux else "neosr"
            custom_degrade = import_module(package + ".utils._usr_studio_custom_degradations").custom_degrade
        if out.size(1) == 1:
            from torchvision.transforms.functional import rgb_to_grayscale

            out = rgb_to_grayscale(custom_degrade(out.expand(-1, 3, -1, -1), profile["custom"]))
        else:
            out = custom_degrade(out, profile["custom"])
        for key, value in profile["custom"].items():
            if key.endswith("_prob") and value and key != "smooth_banding_dark_prob":
                record("custom", key.removesuffix("_prob"))
    return gt, out


@contextmanager
def _deterministic_convolutions():
    cudnn = torch.backends.cudnn
    benchmark, deterministic = cudnn.benchmark, cudnn.deterministic
    try:
        cudnn.benchmark, cudnn.deterministic = False, True
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic = benchmark, deterministic


def feed_fixed(model, data, profile, scale, patch_size, memory_format=torch.contiguous_format):
    if memory_format == torch.preserve_format:
        memory_format = torch.contiguous_format
    with _deterministic_convolutions():
        # Every sample uses the same kernels. The native filters can broadcast one
        # kernel to the whole batch and expect contiguous spatial tensors.
        tensors = {key: data[key][:1].to(model.device, non_blocking=True)
                   for key in ("kernel1", "kernel2", "sinc_kernel")}
        tensors["gt"] = data["gt"].to(model.device, non_blocking=True).contiguous()
        model.gt, model.lq = synthesize(tensors, profile, scale, patch_size, model.jpeger)
        model.gt = model.gt.contiguous(memory_format=memory_format)
        model.lq = model.lq.contiguous(memory_format=memory_format)


def save_debug(model, directory, limit):
    from torchvision.utils import save_image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    index = 1
    while (directory / f"{index:06d}_otf_lq.png").exists():
        index += 1
    if index <= limit or not limit:
        save_image(model.lq, directory / f"{index:06d}_otf_lq.png", padding=0)
        save_image(model.gt, directory / f"{index:06d}_otf_gt.png", padding=0)


def _preview_main():
    import base64
    import io
    import sys
    from contextlib import redirect_stdout

    from PIL import Image

    request = json.loads(sys.stdin.buffer.readline())
    profile, scale = request["profile"], request["scale"]
    patch = request.get("patch_size")
    source = request.get("source")
    sys.path.insert(0, os.getcwd())
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        if profile["engine"] == "redux":
            from traiNNer.utils import DiffJPEG
            from traiNNer.utils.img_util import vipsimfrompath

            if source:
                data = redux_sample(vipsimfrompath(source), source, profile, scale, patch * scale)
        else:
            # NeoSR's module-level RNGs parse argv on import. Use its inference
            # entry point here to avoid initializing training options or setting seeds.
            sys.argv = [sys.argv[0], "--input", "preview", "--scale", str(scale)]
            from neosr.utils import diffjpeg, imfrombytes

            # NeoSR's JPEG constructor explicitly creates two parameters on CUDA.
            diffjpeg.device = torch.device("cpu")
            DiffJPEG = diffjpeg.DiffJPEG

            if source:
                image = imfrombytes(Path(source).read_bytes(), float32=True)
                data = neosr_sample(image, source, profile, scale, patch, request["color"])
        if not source:
            image = Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
            gt = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
            data = _sample(gt, "", profile)
        custom_degrade = None
        if request.get("custom_code"):
            namespace = {}
            exec(compile(request["custom_code"], "<otf_custom_degradations>", "exec"), namespace)
            custom_degrade = namespace["custom_degrade"]
        trace = []
        batch = {key: data[key].unsqueeze(0).contiguous() for key in ("gt", "kernel1", "kernel2", "sinc_kernel")}
        gt, lq = synthesize(batch, profile, scale, patch, DiffJPEG(differentiable=False), custom_degrade, trace)

    def encode(tensor):
        pixels = tensor[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().numpy()
        buf = io.BytesIO()
        Image.fromarray(pixels.squeeze(-1) if pixels.shape[-1] == 1 else pixels).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    print(json.dumps({"gt": encode(gt), "lq": encode(lq), "trace": trace}))


if __name__ == "__main__":
    _preview_main()
