"""Map Studio's fixed OTF controls to the engines' native degradation options."""
from math import inf, isfinite, nextafter, pi

from src.core.otf_custom_degradations import _ALL_CUSTOM_KEYS


KERNEL_TYPES = ("iso", "aniso", "generalized_iso", "generalized_aniso", "plateau_iso", "plateau_aniso")
RESIZE_MODES = ("bilinear", "bicubic", "nearest-exact", "lanczos", "area")
FIXED_OTF_KEY = "otf_fixed"
FIXED_OTF_SIDECAR = "_usr_studio_fixed_otf.json"
FIXED_OTF_ENV = "USRS_FIXED_OTF_PROFILE"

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

# Slider bounds and step. Where the engine has no finite bound, these spans
# cover the usual OTF settings. Typed and saved values still use _value below.
_SIGMA_MIN = 0.01
_RESIZE_MIN = 0.1
_NOISE_MIN = 0.0
_JPEG_MIN, _JPEG_MAX = 1, 99
_KERNEL_MIN, _KERNEL_MAX = 5, 21
_USM_MIN = 1
_ODD_KERNEL_SLIDER = (_KERNEL_MIN, _KERNEL_MAX, 2)

FIXED_SLIDER_RANGES = {
    "blur_sigma": (_SIGMA_MIN, 3.0, 0.01),
    "blur_sigma2": (_SIGMA_MIN, 1.5, 0.01),
    "blur_kernel_size": _ODD_KERNEL_SLIDER,
    "blur_kernel_size2": _ODD_KERNEL_SLIDER,
    "resize_range": (_RESIZE_MIN, 1.5, 0.01),
    "resize_range2": (_RESIZE_MIN, 1.2, 0.01),
    "noise_strength": (_NOISE_MIN, 30.0, 0.1),
    "noise_strength2": (_NOISE_MIN, 25.0, 0.1),
    "jpeg_range": (_JPEG_MIN, _JPEG_MAX, 1),
    "jpeg_range2": (_JPEG_MIN, _JPEG_MAX, 1),
    "final_kernel_range": _ODD_KERNEL_SLIDER,
    "lq_usm_radius_range": (_USM_MIN, 25, 1),
    "posterize_bits_range": (1, 8, 1),
    "banding_levels_range": (2, 256, 1),
    "smooth_banding_levels_range": (2, 256, 1),
    "vhs_strength_range": (0.0, 1.0, 0.01),
    "disc_blur_radius_range": (0.0, 8.0, 0.1),
    "vignette_strength_range": (0.0, 1.0, 0.01),
    "vignette_radius_range": (0.0, 1.0, 0.01),
    "ca_shift_range": (0, 5, 1),
    "halation_strength_range": (0.0, 0.3, 0.005),
    "salt_pepper_amount_range": (0.0, 0.05, 0.0005),
    "quantize_depth_bits_range": (4, 7, 1),
    "aliasing_scale_range": (0.5, 1.0, 0.005),
    "interlace_weave_strength_range": (0.0, 1.0, 0.01),
    "interlace_flicker_strength_range": (0.0, 1.0, 0.01),
    "interlace_blend_strength_range": (0.0, 1.0, 0.01),
    "film_grain_strength_range": (0.0, 0.12, 0.005),
    "film_grain_size_range": (1, 4, 1),
    "oversharp_strength_range": (0.0, 2.0, 0.05),
    "scanlines_strength_range": (0.0, 1.0, 0.01),
    "scanlines_spacing_range": (2, 4, 1),
    "screentone_dot_size": (2, 15, 1),
    "screentone_angle": (0.0, 90.0, 0.5),
    "dithering_color_ch": (2, 8, 1),
    "pixelate_size": (2, 16, 1),
    "sin_shape": (100.0, 600.0, 1),
    "sin_alpha": (0.0, 0.4, 0.01),
    "sin_bias": (0.0, 2.0, 0.01),
    "color_level_high": (0.0, 255.0, 0.5),
    "color_level_low": (0.0, 255.0, 0.5),
    "color_level_gamma": (0.7, 1.5, 0.01),
    "wtp_halo_strength": (0.0, 0.5, 0.01),
    "wtp_halo_radius": (1, 12, 1),
    "saturation_range": (0.0, 1.8, 0.01),
    "shift_range": (0, 8, 1),
    "dct_block_quality_range": (1.0, 100.0, 1),
    "dct_block_size_range": (2, 8, 1),
    "dct_block_chroma_scale_range": (1.0, 2.5, 0.05),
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
    return max(_KERNEL_MIN, min(_KERNEL_MAX, _value(data, key, STAGE_VALUES[key]) | 1))


def fixed_otf_options(data, *, redux):
    """Return model, kernel and Studio custom options for a fixed profile."""
    model, kernels = {}, {}
    for suffix, blur_key in (("", "blur_prob"), ("2", "second_blur_prob")):
        def key(name):
            return name + suffix

        blur_on = _on(data, blur_key)
        model["blur_prob2" if redux and suffix else blur_key] = float(blur_on)
        kernel_type = _choice(data, key("kernel_type"), KERNEL_TYPES)
        sigma = max(_SIGMA_MIN, _value(data, key("blur_sigma"), STAGE_VALUES[key("blur_sigma")]))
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

        factor = max(_RESIZE_MIN, _value(data, key("resize_range"), STAGE_VALUES[key("resize_range")]))
        if not _on(data, key("resize_prob")):
            factor = 1.0
        model[key("resize_range")] = _pair(factor)
        model[key("resize_prob")] = [float(factor > 1), float(factor < 1), float(factor == 1)]

        noise_on = _on(data, key("noise_on"))
        gaussian = noise_on and _choice(data, key("noise_type"), ("gaussian", "poisson")) == "gaussian"
        model[key("gaussian_noise_prob")] = float(gaussian)
        strength = max(_NOISE_MIN, _value(data, key("noise_strength"), STAGE_VALUES[key("noise_strength")]))
        model[key("noise_range")] = _pair(strength if gaussian else 0.0)
        model[key("poisson_scale_range")] = _pair(strength if noise_on and not gaussian else 0.0)
        model[key("gray_noise_prob")] = float(noise_on and _on(data, key("gray_noise_prob")))

        jpeg_on = _on(data, key("jpeg_prob"))
        quality = max(_JPEG_MIN, min(_JPEG_MAX, _value(data, key("jpeg_range"), STAGE_VALUES[key("jpeg_range")])))
        model[key("jpeg_prob")] = float(jpeg_on)
        # DiffJPEG has a zero divisor at 100.
        model[key("jpeg_range")] = _pair(quality)

    for suffix in ("", "2", "3"):
        mode = _choice(data, "resize_mode" + suffix, RESIZE_MODES, default="bicubic")
        model["resize_mode_list" + suffix] = [mode]
        model["resize_mode_prob" + suffix] = [1.0]
    kernels["final_sinc_prob"] = float(_on(data, "final_sinc_prob"))
    if redux:
        kernels["final_kernel_range"] = _pair(_kernel_size(data, "final_kernel_range"))
        model["thicklines_prob"] = float(_on(data, "thicklines_prob"))
        model["lq_usm"] = _on(data, "lq_usm")
        radius = max(_USM_MIN, _value(data, "lq_usm_radius_range", STAGE_VALUES["lq_usm_radius_range"]))
        model["lq_usm_radius_range"] = _pair(radius)

    custom = {key: float(_on(data, key)) for key in _ALL_CUSTOM_KEYS if key.endswith("_prob")}
    if any(custom[key] for key in custom if key != "smooth_banding_dark_prob"):
        custom.update({key: _pair(_value(data, key, default)) for key, default in CUSTOM_VALUES.items()})
        custom.update({key: _choice(data, key, choices) for key, choices in CUSTOM_CHOICES.items()})
        custom["otf_custom_fixed"] = True
    else:
        custom = {}
    return model, kernels, custom


def fixed_otf_profile(data, *, redux, options=None):
    """Exact settings consumed by the engine patch and the preview."""
    model, kernels, custom = options if options is not None else fixed_otf_options(data, redux=redux)
    profile = {
        "engine": "redux" if redux else "neosr",
        "final": {
            "mode": model["resize_mode_list3"][0],
            "sinc": bool(kernels["final_sinc_prob"]),
            "size": _kernel_size(data, "final_kernel_range"),
            "omega_c": 2 * pi / 3,
            "jpeg_before_resize": False,
        },
        "custom": custom,
    }
    for number, suffix, blur in ((1, "", "blur_prob"), (2, "2", "blur_prob2" if redux else "second_blur_prob")):
        profile[f"stage{number}"] = {
            "blur": bool(model[blur]),
            "kernel": kernels["kernel_list" + suffix][0],
            "size": kernels["blur_kernel_size" + suffix],
            "sigma": kernels["blur_sigma" + suffix][0],
            "resize": _on(data, "resize_prob" + suffix),
            "factor": max(_RESIZE_MIN, _value(data, "resize_range" + suffix, STAGE_VALUES["resize_range" + suffix])),
            "mode": model["resize_mode_list" + suffix][0],
            "noise": _on(data, "noise_on" + suffix),
            "noise_type": _choice(data, "noise_type" + suffix, ("gaussian", "poisson")),
            "strength": max(_NOISE_MIN, _value(data, "noise_strength" + suffix, STAGE_VALUES["noise_strength" + suffix])),
            "gray": _on(data, "gray_noise_prob" + suffix),
            "jpeg": bool(model["jpeg_prob" + suffix]),
            "quality": model["jpeg_range" + suffix][0],
        }
    if redux:
        profile.update(usm=bool(model["lq_usm"]), usm_radius=model["lq_usm_radius_range"][0],
                       thicklines=bool(model["thicklines_prob"]))
    return profile


def fixed_otf_controls(profile):
    """Restore Fixed mode even when the optional UI-state sidecar is absent."""
    fields = {"otf_mode": "fixed"}
    for number, suffix, blur in ((1, "", "blur_prob"), (2, "2", "second_blur_prob")):
        stage = profile[f"stage{number}"]
        fields["fixed_" + blur] = stage["blur"]
        for control, field in (("kernel_type", "kernel"), ("blur_kernel_size", "size"),
                               ("blur_sigma", "sigma"), ("resize_prob", "resize"),
                               ("resize_range", "factor"), ("resize_mode", "mode"),
                               ("noise_on", "noise"), ("noise_type", "noise_type"),
                               ("noise_strength", "strength"), ("gray_noise_prob", "gray"),
                               ("jpeg_prob", "jpeg"), ("jpeg_range", "quality")):
            fields["fixed_" + control + suffix] = stage[field]
    final = profile["final"]
    fields.update(fixed_resize_mode3=final["mode"], fixed_final_sinc_prob=final["sinc"],
                  fixed_final_kernel_range=final["size"])
    if "usm" in profile:
        fields.update(fixed_lq_usm=profile["usm"], fixed_lq_usm_radius_range=profile["usm_radius"],
                      fixed_thicklines_prob=profile["thicklines"])
    for key, value in profile.get("custom", {}).items():
        if key != "otf_custom_fixed":
            if key.endswith("_prob"):
                value = bool(value)
            fields["fixed_" + key] = value[0] if isinstance(value, list) else value
    return fields
