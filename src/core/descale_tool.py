"""
descale_tool.py — Pure Python + NumPy (optional SciPy/Torch) inverse-resize ("descale")
and native-resolution detection ("getnative"), without VapourSynth.

Works on BT.709 luma (Y) in float32 [0, 1]. Builds the 1D separable resampling matrix
for each axis (edge-clamped, center-aligned coordinates matching zimg/descale) and
solves the banded least-squares system (A^T A) X = A^T Y.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Iterable, Sequence

import numpy as np

try:
    from scipy.linalg import solveh_banded as _solveh_banded
    from scipy import sparse as _sp
except Exception:  # pragma: no cover - pure numpy fallback
    _solveh_banded = None
    _sp = None


# ── Kernel definitions ────────────────────────────────────────────────────────

KERNEL_PRESETS: dict[str, tuple[str, dict]] = {
    "bilinear": ("bilinear", {}),
    "bicubic": ("bicubic", {"b": 0.0, "c": 0.5}),
    "catmull-rom": ("bicubic", {"b": 0.0, "c": 0.5}),
    "catrom": ("bicubic", {"b": 0.0, "c": 0.5}),
    "mitchell": ("bicubic", {"b": 1.0 / 3.0, "c": 1.0 / 3.0}),
    "hermite": ("bicubic", {"b": 0.0, "c": 0.0}),
    "sharp_bicubic": ("bicubic", {"b": 0.0, "c": 1.0}),
    "lanczos": ("lanczos", {"taps": 3}),
    "spline16": ("spline16", {}),
    "spline36": ("spline36", {}),
}


def _resolve_kernel(kernel: str, kernel_params: dict) -> tuple[str, dict]:
    key = (kernel or "bicubic").strip().lower().replace(" ", "_")
    if key in KERNEL_PRESETS:
        base, defaults = KERNEL_PRESETS[key]
        params = dict(defaults)
        params.update({k: v for k, v in kernel_params.items() if v is not None})
        return base, params
    raise ValueError(f"Unknown kernel: {kernel!r}")


def _kernel_eval_and_support(
    base: str, params: dict
) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
    if base == "bilinear":
        def _k(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            return np.where(ax < 1.0, 1.0 - ax, 0.0)
        return _k, 1.0

    if base == "bicubic":
        b = float(params.get("b", 0.0))
        c = float(params.get("c", 0.5))

        def _k(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            ax2 = ax * ax
            ax3 = ax2 * ax
            p1 = ((12.0 - 9.0 * b - 6.0 * c) * ax3
                  + (-18.0 + 12.0 * b + 6.0 * c) * ax2
                  + (6.0 - 2.0 * b)) / 6.0
            p2 = ((-b - 6.0 * c) * ax3
                  + (6.0 * b + 30.0 * c) * ax2
                  + (-12.0 * b - 48.0 * c) * ax
                  + (8.0 * b + 24.0 * c)) / 6.0
            return np.where(ax < 1.0, p1, np.where(ax < 2.0, p2, 0.0))

        return _k, 2.0

    if base == "lanczos":
        taps = max(1, int(params.get("taps", 3)))

        def _k(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            w = np.sinc(x) * np.sinc(x / taps)
            return np.where(ax < taps, w, 0.0)

        return _k, float(taps)

    if base == "spline16":
        def _k(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            p1 = ((ax - 9.0 / 5.0) * ax - 1.0 / 5.0) * ax + 1.0
            d1 = ax - 1.0
            p2 = ((-1.0 / 3.0 * d1 + 4.0 / 5.0) * d1 - 7.0 / 15.0) * d1
            return np.where(ax < 1.0, p1, np.where(ax < 2.0, p2, 0.0))

        return _k, 2.0

    if base == "spline36":
        def _k(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            p1 = ((13.0 / 11.0 * ax - 453.0 / 209.0) * ax - 3.0 / 209.0) * ax + 1.0
            d1 = ax - 1.0
            p2 = ((-6.0 / 11.0 * d1 + 270.0 / 209.0) * d1 - 156.0 / 209.0) * d1
            d2 = ax - 2.0
            p3 = ((1.0 / 11.0 * d2 - 45.0 / 209.0) * d2 + 26.0 / 209.0) * d2
            return np.where(
                ax < 1.0, p1, np.where(ax < 2.0, p2, np.where(ax < 3.0, p3, 0.0))
            )

        return _k, 3.0

    raise ValueError(f"Unsupported base kernel: {base!r}")


# ── Color space helpers (BT.709) ──────────────────────────────────────────────

_KR = 0.2126
_KG = 0.7152
_KB = 0.0722


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """Convert RGB [H, W, 3] (or 2D [H, W]) float array to BT.709 luma float32 [H, W]."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0]
    return (_KR * arr[:, :, 0] + _KG * arr[:, :, 1] + _KB * arr[:, :, 2]).astype(
        np.float32
    )


def rgb_to_ycbcr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGB float32 [H, W, 3] in [0, 1] to BT.709 (Y, Cb, Cr)."""
    arr = np.asarray(img, dtype=np.float32)
    y = _KR * arr[:, :, 0] + _KG * arr[:, :, 1] + _KB * arr[:, :, 2]
    cb = (arr[:, :, 2] - y) / (2.0 * (1.0 - _KB))
    cr = (arr[:, :, 0] - y) / (2.0 * (1.0 - _KR))
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Convert BT.709 (Y, Cb, Cr) back to RGB float32 [H, W, 3] clipped to [0, 1]."""
    r = y + 2.0 * (1.0 - _KR) * cr
    b = y + 2.0 * (1.0 - _KB) * cb
    g = (y - _KR * r - _KB * b) / _KG
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


# ── 1D resampling matrix & banded least-squares solver ────────────────────────

def build_resample_matrix(
    src_len: int,
    dst_len: int,
    kernel: str = "bicubic",
    **kernel_params,
) -> np.ndarray:
    """Build the 1D resampling matrix A of shape (dst_len, src_len) mapping
    a signal of length `src_len` to length `dst_len` with edge-clamped boundaries
    and center-aligned pixel coordinates.
    """
    if src_len <= 0 or dst_len <= 0:
        raise ValueError(f"Invalid lengths: src_len={src_len}, dst_len={dst_len}")
    if src_len == dst_len:
        return np.eye(src_len, dtype=np.float64)

    base, params = _resolve_kernel(kernel, kernel_params)
    k_fn, support = _kernel_eval_and_support(base, params)

    scale = max(1.0, float(src_len) / float(dst_len))
    radius = support * scale
    half_span = int(np.ceil(radius)) + 1

    i = np.arange(dst_len, dtype=np.float64)[:, None]
    centers = (i + 0.5) * (float(src_len) / float(dst_len)) - 0.5
    offsets = np.arange(-half_span, half_span + 1, dtype=np.int64)[None, :]
    j = np.floor(centers).astype(np.int64) + offsets

    weights = k_fn((centers - j) / scale)
    row_sums = weights.sum(axis=1, keepdims=True)
    # Guard against degenerate zero-sum rows (should not occur for standard kernels).
    row_sums = np.where(np.abs(row_sums) > 1e-12, row_sums, 1.0)
    weights = weights / row_sums

    j_clamped = np.clip(j, 0, src_len - 1)
    mat = np.zeros((dst_len, src_len), dtype=np.float64)
    rows = np.arange(dst_len, dtype=np.int64)[:, None]
    np.add.at(mat, (rows, j_clamped), weights)
    return mat


def _mat_apply(mat: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute `mat @ x` using sparse CSR when SciPy is available."""
    if _sp is not None:
        return _sp.csr_matrix(mat) @ x
    return mat @ x


def _solve_axis(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve least-squares `mat @ X ≈ rhs` along axis 0 via banded normal equations."""
    n = mat.shape[1]
    if _sp is not None and _solveh_banded is not None:
        s = _sp.csr_matrix(mat)
        ata = (s.T @ s).toarray()
        atb = s.T @ rhs
    else:
        ata = mat.T @ mat
        atb = mat.T @ rhs

    # Small diagonal regularization handles near-singular boundary modes safely.
    ata[np.diag_indices(n)] += 1e-10

    if _solveh_banded is not None:
        # Determine upper half-bandwidth of symmetric matrix `ata`.
        nz = np.nonzero(np.abs(ata) > 1e-15)
        bw = int(np.max(np.abs(nz[0] - nz[1]))) if nz[0].size else 0
        if bw < n:
            ab = np.zeros((bw + 1, n), dtype=np.float64)
            for k in range(bw + 1):
                ab[bw - k, k:] = np.diagonal(ata, offset=k)
            return _solveh_banded(ab, atb, lower=False, overwrite_ab=True, overwrite_b=True)

    return np.linalg.solve(ata, atb)


def upscale_1d_sep(
    img_y: np.ndarray,
    width: int,
    height: int,
    kernel: str = "bicubic",
    **kernel_params,
) -> np.ndarray:
    """Forward 2D separable resize of luma (or 2D array) from (src_h, src_w) to (height, width)."""
    y = rgb_to_y(img_y).astype(np.float64, copy=False)
    src_h, src_w = y.shape
    out = y
    if height != src_h:
        ah = build_resample_matrix(src_h, height, kernel=kernel, **kernel_params)
        out = _mat_apply(ah, out)
    if width != src_w:
        aw = build_resample_matrix(src_w, width, kernel=kernel, **kernel_params)
        out = _mat_apply(aw, out.T).T
    return out.astype(np.float32)


def descale(
    img_y: np.ndarray,
    width: int,
    height: int,
    kernel: str = "bicubic",
    *,
    clip: bool = False,
    **kernel_params,
) -> np.ndarray:
    """Invert an upscale from (width, height) to `img_y.shape[:2]` by solving the
    separable least-squares resampling system per axis.

    Parameters
    ----------
    img_y : np.ndarray
        2D luma [H, W] or RGB [H, W, 3] array (converted to BT.709 luma float32).
    width, height : int
        Target native dimensions (must be <= source dimensions for true descaling).
    kernel : str
        One of: bilinear, bicubic, catmull-rom, mitchell, hermite, sharp_bicubic,
        lanczos, spline16, spline36.
    clip : bool
        If True, clip output to [0.0, 1.0]. Kept False by default so re-upscale
        error in `getnative` preserves ringing cancellation.
    """
    y = rgb_to_y(img_y).astype(np.float64, copy=False)
    src_h, src_w = y.shape
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid target size: {width}x{height}")

    out = y
    if height != src_h:
        ah = build_resample_matrix(height, src_h, kernel=kernel, **kernel_params)
        out = _solve_axis(ah, out)
    if width != src_w:
        aw = build_resample_matrix(width, src_w, kernel=kernel, **kernel_params)
        out = _solve_axis(aw, out.T).T

    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


# ── Native resolution detection (getnative) ───────────────────────────────────

def compute_native_width(height: int, src_w: int, src_h: int) -> int:
    """Compute even width preserving source aspect ratio, matching getnative."""
    w = int(round(height * src_w / src_h))
    if w % 2 != 0:
        w += 1
    return max(2, min(w, src_w))


def find_local_minima(
    heights: Sequence[int],
    errors: Sequence[float],
    max_candidates: int = 8,
) -> list[dict]:
    """Return local minima (plus global minimum) sorted by lowest error."""
    if not heights or not errors:
        return []
    h_arr = np.asarray(heights, dtype=np.int64)
    e_arr = np.asarray(errors, dtype=np.float64)
    n = len(e_arr)
    minima_idx: list[int] = []
    for i in range(n):
        left_ok = (i == 0) or (e_arr[i] <= e_arr[i - 1])
        right_ok = (i == n - 1) or (e_arr[i] <= e_arr[i + 1])
        if left_ok and right_ok and (
            (i > 0 and e_arr[i] < e_arr[i - 1]) or (i < n - 1 and e_arr[i] < e_arr[i + 1]) or n == 1
        ):
            minima_idx.append(i)
    if not minima_idx:
        minima_idx = [int(np.argmin(e_arr))]

    # Score prominence relative to local neighborhood median.
    results = []
    for idx in minima_idx:
        lo = max(0, idx - 10)
        hi = min(n, idx + 11)
        local_med = float(np.median(e_arr[lo:hi]))
        err = float(e_arr[idx])
        ratio = err / (local_med + 1e-12)
        results.append({
            "height": int(h_arr[idx]),
            "error": err,
            "local_median": local_med,
            "dip_ratio": ratio,
        })
    results.sort(key=lambda d: (d["error"], d["dip_ratio"]))
    return results[:max_candidates]


def getnative(
    img_y: np.ndarray,
    kernel: str = "bicubic",
    heights: Iterable[int] = range(500, 1001),
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    **kernel_params,
) -> dict:
    """Sweep candidate heights, descale and re-upscale for each, and measure the
    relative L1 error against the source luma.

    Returns a dict with:
      - `heights`: list[int]
      - `errors`: list[float]
      - `best_height`: int
      - `best_error`: float
      - `candidates`: list[dict] (local minima sorted by lowest error)
      - `cancelled`: bool
    """
    y = rgb_to_y(img_y)
    src_h, src_w = y.shape
    y64 = y.astype(np.float64)
    y_norm = float(np.mean(np.abs(y64))) + 1e-12

    h_list = [int(h) for h in heights if 2 <= int(h) <= src_h]
    total = len(h_list)
    out_heights: list[int] = []
    out_errors: list[float] = []
    cancelled = False

    # Pre-resolve kernel once; horizontal/vertical matrices are built per height.
    for idx, h in enumerate(h_list):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        w = compute_native_width(h, src_w, src_h)
        ah = build_resample_matrix(h, src_h, kernel=kernel, **kernel_params) if h != src_h else None
        aw = build_resample_matrix(w, src_w, kernel=kernel, **kernel_params) if w != src_w else None

        # Descale
        d = y64
        if ah is not None:
            d = _solve_axis(ah, d)
        if aw is not None:
            d = _solve_axis(aw, d.T).T

        # Re-upscale using the exact forward matrices
        r = d
        if ah is not None:
            r = _mat_apply(ah, r)
        if aw is not None:
            r = _mat_apply(aw, r.T).T

        rel_err = float(np.mean(np.abs(r - y64))) / y_norm
        out_heights.append(h)
        out_errors.append(rel_err)

        if progress_cb is not None:
            progress_cb(idx + 1, total)

    candidates = find_local_minima(out_heights, out_errors)
    best_h = candidates[0]["height"] if candidates else (out_heights[0] if out_heights else src_h)
    best_e = candidates[0]["error"] if candidates else 0.0
    return {
        "heights": out_heights,
        "errors": out_errors,
        "best_height": best_h,
        "best_error": best_e,
        "candidates": candidates,
        "cancelled": cancelled,
    }


# ── Image & folder descaling ──────────────────────────────────────────────────

def descale_rgb(
    img_rgb: np.ndarray,
    width: int,
    height: int,
    kernel: str = "bicubic",
    *,
    luma_only: bool = False,
    **kernel_params,
) -> np.ndarray:
    """Descale an RGB [H, W, 3] float32 [0, 1] image to (width, height).
    If `luma_only` is False, chroma (Cb/Cr, BT.709) is resized with bicubic.
    Returns float32 [height, width, 3] (or [height, width] if `luma_only=True`) in [0, 1].
    """
    arr = np.asarray(img_rgb, dtype=np.float32)
    if arr.ndim == 2 or luma_only:
        y_d = descale(arr, width, height, kernel=kernel, clip=True, **kernel_params)
        return y_d

    from src.core.image_io import resize_float

    y, cb, cr = rgb_to_ycbcr(arr)
    y_d = descale(y, width, height, kernel=kernel, clip=False, **kernel_params)
    # OpenCV returns a 2D plane for one channel, while Pillow keeps the channel axis.
    cb_d = resize_float(cb[:, :, None], (width, height)).reshape(height, width)
    cr_d = resize_float(cr[:, :, None], (width, height)).reshape(height, width)
    return ycbcr_to_rgb(y_d, cb_d, cr_d)


def descale_folder(
    in_dir: str,
    out_dir: str,
    height: int,
    kernel: str = "bicubic",
    *,
    width: int | None = None,
    luma_only: bool = False,
    bit_depth: int = 8,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    **kernel_params,
) -> dict:
    """Descale all supported images in `in_dir` and write PNGs to `out_dir`."""
    from PIL import Image
    from src.core.image_io import read_float01, write16

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
    files = sorted(
        f for f in os.listdir(in_dir)
        if os.path.splitext(f)[1].lower() in exts
        and os.path.isfile(os.path.join(in_dir, f))
    )
    os.makedirs(out_dir, exist_ok=True)
    total = len(files)
    written = 0
    cancelled = False

    for idx, fname in enumerate(files):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        src_path = os.path.join(in_dir, fname)
        arr = read_float01(src_path)
        src_h, src_w = arr.shape[:2]
        tgt_w = width if width is not None else compute_native_width(height, src_w, src_h)
        res = descale_rgb(
            arr, tgt_w, height, kernel=kernel, luma_only=luma_only, **kernel_params
        )
        out_name = os.path.splitext(fname)[0] + ".png"
        out_path = os.path.join(out_dir, out_name)

        if res.ndim == 2:
            res_rgb = np.repeat(res[:, :, None], 3, axis=2)
        else:
            res_rgb = res

        if bit_depth == 16:
            write16(out_path, res_rgb)
        else:
            u8 = np.clip(res_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
            if luma_only:
                Image.fromarray(u8[:, :, 0], mode="L").save(out_path)
            else:
                Image.fromarray(u8, mode="RGB").save(out_path)

        written += 1
        if progress_cb is not None:
            progress_cb(idx + 1, total, fname)

    return {"total": total, "written": written, "cancelled": cancelled, "out_dir": out_dir}


# ── Self-test ─────────────────────────────────────────────────────────────────

def _run_selftest() -> int:
    rng = np.random.default_rng(42)
    # Smooth-ish + high-frequency synthetic 720p luma so all kernels have rich spectrum
    native_h, native_w = 720, 1280
    up_h, up_w = 1080, 1920
    yy, xx = np.mgrid[0:native_h, 0:native_w].astype(np.float32)
    base_pattern = (
        0.5
        + 0.25 * np.sin(xx * 0.17) * np.cos(yy * 0.13)
        + 0.15 * rng.uniform(-1.0, 1.0, size=(native_h, native_w)).astype(np.float32)
    )
    img_720 = np.clip(base_pattern, 0.05, 0.95).astype(np.float32)

    tests: list[tuple[str, dict]] = [
        ("bilinear", {}),
        ("bicubic", {"b": 0.0, "c": 0.5}),       # Catmull-Rom
        ("bicubic", {"b": 1 / 3, "c": 1 / 3}),   # Mitchell
        ("bicubic", {"b": 0.0, "c": 0.0}),       # Hermite
        ("bicubic", {"b": 0.0, "c": 1.0}),       # Sharp bicubic
        ("lanczos", {"taps": 3}),
        ("spline16", {}),
        ("spline36", {}),
    ]

    all_ok = True
    print(f"Descale self-test: {native_w}x{native_h} -> {up_w}x{up_h} -> getnative(700..740)")
    for kernel, params in tests:
        img_1080 = upscale_1d_sep(img_720, up_w, up_h, kernel=kernel, **params)
        gn = getnative(img_1080, kernel=kernel, heights=range(700, 741), **params)
        rec_720 = descale(img_1080, native_w, native_h, kernel=kernel, **params)
        rec_err = float(np.mean(np.abs(rec_720 - img_720)))

        found_h = gn["best_height"]
        reup_err = gn["best_error"]
        ok = (found_h == native_h) and (reup_err < 1e-4) and (rec_err < 1e-3)
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        p_str = f" {params}" if params else ""
        print(
            f"  [{status}] {kernel}{p_str}: best_h={found_h}, "
            f"reup_err={reup_err:.2e}, rec_err={rec_err:.2e}"
        )

    return 0 if all_ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descale / getnative core tool")
    parser.add_argument("--selftest", action="store_true", help="Run 720p->1080p self-test")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(_run_selftest())

