"""Map Studio's fixed OTF controls to the engines' native degradation options."""
from math import inf, isfinite, nextafter

from src.core.otf_custom_degradations import _ALL_CUSTOM_KEYS


KERNEL_TYPES = ("iso", "aniso", "generalized_iso", "generalized_aniso", "plateau_iso", "plateau_aniso")
RESIZE_MODES = ("bilinear", "bicubic", "nearest-exact", "lanczos", "area")
NEOSR_RESIZE_MODES = ("area", "bilinear", "bicubic")
NEOSR_KERNEL_SIZES = tuple(range(7, 22, 2))

# Includes the inputs of the two coupled effects even when their individual gates are off.
CUSTOM_VALUES = {
    "posterize_bits_range": 6, "banding_levels_range": 48,
    "smooth_banding_levels_range": 88, "vhs_strength_range": 0.3,
    "disc_blur_radius_range": 5.0, "vignette_strength_range": 0.4,
    "vignette_radius_range": 0.6, "ca_shift_range": 3, "halation_strength_range": 0.175,
    "salt_pepper_amount_range": 0.0255, "quantize_depth_bits_range": 6,
    "aliasing_scale_range": 0.675, "interlace_weave_strength_range": 0.75,
    "interlace_flicker_strength_range": 0.25, "interlace_blend_strength_range": 0.65,
    "film_grain_strength_range": 0.075, "film_grain_size_range": 2,
    "oversharp_strength_range": 1.25, "scanlines_strength_range": 0.35,
    "scanlines_spacing_range": 3, "screentone_dot_size": 11, "screentone_angle": 45.0,
    "dithering_color_ch": 5, "pixelate_size": 9, "sin_shape": 350.0,
    "sin_alpha": 0.25, "sin_bias": 1.0, "color_level_high": 237.5,
    "color_level_low": 17.5, "color_level_gamma": 1.1, "wtp_halo_strength": 0.3,
    "wtp_halo_radius": 8, "saturation_range": 1.05, "shift_range": 4,
    "dct_block_quality_range": 50.0, "dct_block_size_range": 4,
    "dct_block_chroma_scale_range": 2.0,
}
CUSTOM_CHOICES = {
    "screentone_dot_type": ("circle", "ellipse", "square", "cross"),
    "screentone_color_space": ("rgb", "cmyk", "hsv", "gray"),
    "dithering_type": ("ordered", "quantize"),
    "sin_orientation": ("horizontal", "vertical"),
    "subsampling_format": ("4:2:0", "4:4:4", "4:2:2", "4:1:1"),
    "subsampling_yuv": ("601", "709", "2020"),
    "shift_axis": ("horizontal", "vertical", "both"),
    "dct_block_yuv": ("601", "709", "2020"),
}
STAGE_VALUES = {
    "blur_sigma": 1.0, "blur_kernel_size": 17, "resize_range": 0.75,
    "noise_strength": 1.0, "jpeg_range": 85,
    "blur_sigma2": 0.8, "blur_kernel_size2": 17, "resize_range2": 0.75,
    "noise_strength2": 1.0, "jpeg_range2": 90,
    "final_kernel_range": 17, "lq_usm_radius_range": 9,
}


def _value(data, key, default):
    try:
        value = float(str(data.get("fixed_" + key, default)).replace(",", "."))
    except (TypeError, ValueError):
        return default
    if not isfinite(value):
        return default
    return int(round(value)) if isinstance(default, int) else value


def _on(data, key):
    return str(data.get("fixed_" + key, False)).lower() in ("true", "1", "1.0", "yes", "on")


def _choice(data, key, choices, default=None):
    value = str(data.get("fixed_" + key, ""))
    return value if value in choices else (default or choices[0])


def _pair(value):
    return [value, value]


def _kernel_size(data, key):
    return max(5, min(21, _value(data, key, STAGE_VALUES[key]) | 1))


def fixed_otf_options(data, *, redux):
    """Return model, kernel and Studio custom options for a fixed profile."""
    model, kernels = {}, {}
    for suffix, blur_key in (("", "blur_prob"), ("2", "second_blur_prob")):
        def key(name):
            return name + suffix

        blur_on = _on(data, blur_key)
        model["blur_prob2" if redux and suffix else blur_key] = float(blur_on)
        kernel_type = _choice(data, key("kernel_type"), KERNEL_TYPES)
        sigma = max(0.01, _value(data, key("blur_sigma"), STAGE_VALUES[key("blur_sigma")]))
        if not redux and not suffix and not blur_on:
            # NeoSR always filters stage 1. This Gaussian samples as a unit impulse.
            kernel_type, sigma = "iso", 0.01
        size = _kernel_size(data, key("blur_kernel_size"))
        kernels.update({
            key("kernel_list"): [kernel_type], key("kernel_prob"): [1.0],
            # Both engines assert lower < upper before drawing sigma. An adjacent
            # float64 bound preserves the chosen value to training precision.
            key("blur_sigma"): [sigma, nextafter(sigma, inf)], key("blur_kernel_size"): size,
            key("sinc_prob"): 0.0, key("betag_range"): [1.0, 1.0],
            key("betap_range"): [1.0, 1.0],
        })
        if redux:
            kernels[key("kernel_range")] = _pair(size)

        factor = max(0.1, _value(data, key("resize_range"), STAGE_VALUES[key("resize_range")]))
        if not _on(data, key("resize_prob")):
            factor = 1.0
        model[key("resize_range")] = _pair(factor)
        model[key("resize_prob")] = [float(factor > 1), float(factor < 1), float(factor == 1)]

        noise_on = _on(data, key("noise_on"))
        gaussian = noise_on and _choice(data, key("noise_type"), ("gaussian", "poisson")) == "gaussian"
        model[key("gaussian_noise_prob")] = float(gaussian)
        strength = max(0.0, _value(data, key("noise_strength"), STAGE_VALUES[key("noise_strength")]))
        model[key("noise_range")] = _pair(strength if gaussian else 0.0)
        model[key("poisson_scale_range")] = _pair(strength if noise_on and not gaussian else 0.0)
        model[key("gray_noise_prob")] = float(noise_on and _on(data, key("gray_noise_prob")))

        jpeg_on = _on(data, key("jpeg_prob"))
        quality = max(1, min(99, _value(data, key("jpeg_range"), STAGE_VALUES[key("jpeg_range")])))
        model[key("jpeg_prob")] = float(jpeg_on)
        # DiffJPEG has a zero divisor at 100. Stock NeoSR always executes JPEG.
        model[key("jpeg_range")] = _pair(99 if not redux and not jpeg_on else quality)

    for suffix in ("", "2", "3"):
        mode = _choice(data, "resize_mode" + suffix, RESIZE_MODES, default="bicubic")
        model["resize_mode_list" + suffix] = [mode]
        model["resize_mode_prob" + suffix] = [1.0]
    kernels["final_sinc_prob"] = float(_on(data, "final_sinc_prob"))
    if redux:
        kernels["final_kernel_range"] = _pair(_kernel_size(data, "final_kernel_range"))
        model["thicklines_prob"] = float(_on(data, "thicklines_prob"))
        model["lq_usm"] = _on(data, "lq_usm")
        radius = max(1, _value(data, "lq_usm_radius_range", STAGE_VALUES["lq_usm_radius_range"]))
        model["lq_usm_radius_range"] = _pair(radius)

    custom = {key: float(_on(data, key)) for key in _ALL_CUSTOM_KEYS if key.endswith("_prob")}
    if any(custom[key] for key in custom if key != "smooth_banding_dark_prob"):
        custom.update({key: _pair(_value(data, key, default)) for key, default in CUSTOM_VALUES.items()})
        custom.update({key: _choice(data, key, choices) for key, choices in CUSTOM_CHOICES.items()})
        custom["otf_custom_fixed"] = True
    else:
        custom = {}
    return model, kernels, custom
