"""Shared PSNR, SSIM and image loading for dataset validation tools."""


def psnr(a, b):
    """PSNR in dB; None for identical images (infinite — left out of the average instead
    of counting an arbitrary 99 dB)."""
    import numpy as np
    mse = float(np.mean((a - b) ** 2))
    return None if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)


def _box(x, r=3):
    """Mean over a (2r+1)^2 window, reflect-padded (integral image: no SciPy needed —
    SSIM used to vanish silently when SciPy was missing)."""
    import numpy as np
    k = 2 * r + 1
    xp = np.pad(x, r, mode="reflect")
    c = np.cumsum(np.cumsum(xp, 0, dtype=np.float64), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a, b):
    import numpy as np
    a = a.mean(axis=2); b = b.mean(axis=2)
    mu_a, mu_b = _box(a), _box(b)
    va = _box(a * a) - mu_a ** 2
    vb = _box(b * b) - mu_b ** 2
    vab = _box(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * vab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(np.clip(s, 0, 1).mean())


def load01(path):
    """RGB float in [0, 1], keeping 16-bit PNG/TIFF precision."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(im, np.float32) / 65535.0
            return np.repeat(arr[..., None], 3, axis=2)
    from .image_io import read_float01
    return read_float01(path)
