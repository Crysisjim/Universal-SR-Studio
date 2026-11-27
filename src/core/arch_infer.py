"""
arch_infer.py — rebuild HEART / NERVE (traiNNer-redux master, Phhofm) from a bare
state_dict. spandrel doesn't know these archs, so every inference tool (Quick Upscale
in-process, the portable-mode runner, the persistent worker, the ONNX converter) needs
the exact constructor kwargs, read back from the tensor shapes.

Pure-Python on purpose (only reads `.shape`): this file is shipped loose next to the
venv runner scripts and imported by them as well as by the app, so the inference rules
live in one place.

Not recoverable from the weights, left at the official defaults:
  - HEART window_size (32): the RIB bias works on normalized window coordinates, so the
    weights load at any window size — a model trained with a non-default window_size
    would load fine but attend over the wrong window.
"""
from __future__ import annotations

import math
import re

if __package__:
    from .translations import script_tr as tr
else:
    from translations import script_tr as tr


LSM_ARCHS = frozenset({"lsm_light", "lsm_s", "lsm"})
NTIRE_ARCHS = frozenset({"spanv2", "spanv2_f48", "dwmamba"})

#: Archs that take a single image. MoTSR is a video model (5 frames + recurrence) and
#: only runs through Quick Upscale's sequence pipeline.
IMAGE_ARCHS = {"heart", "nerve", "pulse", "wiresr", "fdat_rd", "fdat_rd3", "dat_iln", "scunet_aaf6aa", "wsr",
               "dual", "spanf3", "ucan", "ucan_l"} | LSM_ARCHS | NTIRE_ARCHS

UCAN_SIGNATURE = (
    "rg_1.residual_group.attn1.relative_position_bias_table.weight",
    "rg_1.residual_group.blocks.0.l_attn.pos_emb.sin_coef",
    "rg_2.residual_group.blocks.0.l_attn.lepe.weight",
)

FDAT_RD3_SIGNATURE = frozenset({
    "MetaFDATRD3", "conv_first.1.weight", "groups.0.blocks.0.n1.weight",
    "groups.0.blocks.0.ffn.fc1.weight", "upsampler.0.weight", "upsampler.2.weight",
    "upsampler.3.weight",
})


#: Video archs built here for Quick Upscale's sequence pipeline.
SEQUENCE_ARCHS = {"motsr", "tfdat", "tfdatv2"}


def detect_lsm(state_dict) -> str | None:
    """Identify LSM even when only the key names are available."""
    if not {"before_RG.1.weight", "layers.0.blocks.1.lru.lru_core.nu_log",
            "layers.0.blocks.1.lru.lru_core.theta_log", "upsample.0.weight"} <= state_dict.keys():
        return None
    if "conv_last.weight" not in state_dict:
        return "lsm_light"
    # The published LSM 2x file has the same six-group layout as LSM-S.
    return "lsm" if "layers.6.blocks.0.gamma" in state_dict else "lsm_s"


def detect_ntire(state_dict) -> str | None:
    """Identify the NTIRE models from keys, using the width for SPANV2 presets when available."""
    if {"block_1.c1.conv.weight", "block_2.guidance_map_conv.weight",
        "conv_near.weight", "pointwise_conv.weight"} <= state_dict.keys():
        stem = state_dict["block_1.c1.conv.weight"]
        return "spanv2_f48" if stem is not None and stem.shape[0] == 48 else "spanv2"
    if {"relative_position_index_SA", "layers.0.layers.0.ll_branch.assm.selectiveScan.A_logs",
        "layers.0.layers.0.cfi.struct_conv.weight", "layers.0.layers.0.hf_compress.weight"} <= state_dict.keys():
        return "dwmamba"
    return None


def detect(state_dict) -> str | None:
    """Arch name if the key layout matches one handled here, else None."""
    lsm_arch = detect_lsm(state_dict)
    if lsm_arch:
        return lsm_arch
    ntire_arch = detect_ntire(state_dict)
    if ntire_arch:
        return ntire_arch
    keys = state_dict.keys()
    # The author marks RD3 explicitly. RD/RD2 instead carry upsampler.MetaUpsample.
    if FDAT_RD3_SIGNATURE <= keys:
        return "fdat_rd3"
    # FDAT-RD before anything FDAT-like: its checkpoints also satisfy FDAT's detection.
    if ("groups.0.blocks.0.attn.rel_pos_bias" in state_dict
            and "groups.0.blocks.2.attn.dictionary" in state_dict
            and "upsampler.MetaUpsample" in state_dict
            and ("conv_first.weight" in state_dict or "conv_first.1.weight" in state_dict)):
        return "fdat_rd"
    # WSR (Rift73): wide residual trunk + LR/4 context stream (+ Halo attention).
    if ("stem.sk.weight" in state_dict and "context_stem.sk.weight" in state_dict
            and "reconstruct.weight" in state_dict and "gates.0.project.weight" in state_dict):
        return "wsr"
    # DUAL (Rift73): dual-context transformer, two-path stem.
    if ("stem.direct.expand.weight" in state_dict and "stem.sequential.reduce.weight" in state_dict
            and any(k.startswith("groups.0.layers.") for k in keys)):
        return "dual"
    if ("flow_net.dec1.0.weight" in state_dict and "temporal_fusion.fuse.0.weight" in state_dict
            and "align_refine.body.0.weight" in state_dict):
        return "tfdatv2"
    if ("flow_net.flow_pred.weight" in state_dict and "temporal_fuse.0.weight" in state_dict
            and "conv_first.weight" in state_dict):
        return "tfdat"
    if ("temporal.compress.weight" in state_dict and "feedback_older.0.weight" in state_dict
            and "gblocks.1.weight" in state_dict):
        return "motsr"
    if ("blocks.0.mix.stripe_h.weight" in state_dict and "blocks.0.mix.diag_m.weight" in state_dict
            and "upsampler.MetaUpsample" in state_dict
            and ("conv_first.weight" in state_dict or "conv_first.1.weight" in state_dict)):
        return "wiresr"
    if ("conv_first.weight" in state_dict
            and any(k.endswith(".attn.to_hidden") and ".residual_group.blocks." in k for k in keys)):
        return "heart"
    if ("stem.weight" in state_dict and "upsampler.0.weight" in state_dict
            and "blocks.0.conv1.weight" in state_dict
            and len(state_dict["stem.weight"].shape) == 4
            and state_dict["stem.weight"].shape[2] == 5):
        return "nerve"
    # PULSE (Phhofm, HF Phips/PULSE): stem conv + body of Conv-ReLU-Conv blocks + biased
    # PixelShuffle head; the MKS2013 base is a non-persistent buffer (not in the weights).
    if ("stem.weight" in state_dict and "body.0.conv1.weight" in state_dict
            and "body.0.conv2.weight" in state_dict and "head.0.weight" in state_dict
            and "head.0.bias" in state_dict
            and all(k in ("stem.weight", "head.0.weight", "head.0.bias")
                    or re.fullmatch(r"body\.\d+\.conv[12]\.weight", k) for k in keys)):
        return "pulse"
    if all(key in state_dict for key in UCAN_SIGNATURE):
        # The preset's extra hybrid blocks have the same layout as the first four.
        return ("ucan_l" if "rg_1.residual_group.blocks.5.scale1" in state_dict
                else "ucan")
    # DAT-iLN (traiNNer-redux): DAT with a LayerNorm before the residual groups.
    if ("before_RG.norm.weight" in state_dict and "conv_first.weight" in state_dict
            and any(k.startswith("layers.0.blocks.0.attn.attns.") for k in keys)):
        return "dat_iln"
    # SCUNet_aaf6aa (traiNNer-redux): SCUNet + residual conv + RRDB upsampler. spandrel
    # loads it as plain SCUNet and fails on the extra layers.
    if ("m_head.0.weight" in state_dict and "m_tail.0.weight" in state_dict
            and any(k.startswith(("m_upsample.", "m_res.")) for k in keys)):
        return "scunet_aaf6aa"
    # SPANF3 (traiNNer-redux, AnimeJaNai V3.1 family): SPAN blocks with att_conv and a
    # Conv3XC to_pixel head. Plain SPAN has upsampler.0 instead; spandrel knows neither.
    if ("conv_cat.weight" in state_dict and "to_pixel.sk.weight" in state_dict
            and "block_1.att_conv.weight" in state_dict):
        return "spanf3"
    return None


# DAT-iLN presets of the engine. Their hyper-parameters (split sizes, expansion…) are
# not all readable from the shapes, so the preset whose state_dict matches exactly wins.
_DAT_ILN_PRESETS = ("dat_iln", "dat_iln_s", "dat_iln_2", "dat_iln_light")


def _pixelshuffle_scale(sd, key: str, default: int = 0) -> int:
    """Scale from a pixel-shuffle conv (out = 3 * scale^2)."""
    if key in sd:
        ch = int(sd[key].shape[0])
        s = int(round(math.sqrt(ch / 3)))
        if s >= 1 and 3 * s * s == ch:
            return s
    return default


def _build_dat_iln(state_dict):
    import traiNNer.archs.dat_iln_arch as m
    want = {k: tuple(v.shape) for k, v in state_dict.items()}
    s0 = _pixelshuffle_scale(state_dict, "upsample.0.weight")
    scales = [s0] if s0 else [2, 4, 1, 3]
    upsampler = "pixelshuffle" if "conv_before_upsample.0.weight" in state_dict else "pixelshuffledirect"
    unshuffle = int(state_dict["conv_first.weight"].shape[1]) > 3
    for name in _DAT_ILN_PRESETS:
        for s in scales:
            try:
                net = getattr(m, name)(scale=s, upsampler=upsampler, unshuffle_mod=unshuffle)
            except Exception:
                continue
            if {k: tuple(v.shape) for k, v in net.state_dict().items()} == want:
                net.load_state_dict(dict(state_dict), strict=True)
                return net, s, {"scale": s, "preset": name, "upsampler": upsampler}
    raise RuntimeError(tr(
        "DAT-iLN : aucun preset du moteur (dat_iln / _s / _2 / _light) ne "
        "correspond à ces poids (hyper-paramètres modifiés ?)",
        "DAT-iLN: no engine preset (dat_iln / _s / _2 / _light) matches these weights (custom hyperparameters?)",
    ))


def nerve_kwargs(sd) -> dict:
    dim = int(sd["stem.weight"].shape[0])
    in_ch = int(sd["stem.weight"].shape[1])
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    head_out = int(sd["upsampler.0.weight"].shape[0])
    out_ch = in_ch
    scale = int(round(math.sqrt(head_out / out_ch)))
    return {"scale": scale, "in_ch": in_ch, "out_ch": out_ch, "dim": dim, "n_blocks": n_blocks}


def pulse_kwargs(sd) -> dict:
    """PULSE: dim 48 = `pulse`, dim 32 = `pulse_fast`; any dim / depth rebuilt via the class."""
    dim = int(sd["stem.weight"].shape[0])
    in_ch = int(sd["stem.weight"].shape[1])
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    out_ch = in_ch
    scale = int(round(math.sqrt(int(sd["head.0.weight"].shape[0]) / out_ch)))
    return {"scale": scale, "in_ch": in_ch, "out_ch": out_ch, "dim": dim, "n_blocks": n_blocks}


def spanv2_kwargs(sd) -> dict:
    width, in_ch = (int(n) for n in sd["block_1.c1.conv.weight"].shape[:2])
    scale = math.isqrt(int(sd["conv_near.weight"].shape[0]) // in_ch)
    return {
        "scale": scale,
        "feature_channels": width,
        "num_in_ch": in_ch,
        "num_out_ch": int(sd["pointwise_conv.weight"].shape[0]) // scale ** 2,
        "bias": "block_1.c1.conv.bias" in sd,
    }


def dwmamba_kwargs(sd) -> dict:
    embed_dim, in_ch = (int(n) for n in sd["conv_first.weight"].shape[:2])
    groups = {}
    for key in sd:
        match = re.fullmatch(r"layers\.(\d+)\.layers\.(\d+)\.ll_branch\.win_mhsa\.relative_position_bias_table", key)
        if match:
            group, block = map(int, match.groups())
            depth, heads = groups.get(group, (0, int(sd[key].shape[1])))
            groups[group] = max(depth, block + 1), heads
    depths, num_heads = zip(*(groups[group] for group in sorted(groups)))

    if "conv_up1.weight" in sd:
        upsampler, scale = "nearest+conv", 4
    elif "conv_before_upsample.0.weight" in sd:
        upsampler = "pixelshuffle"
        stages = [key for key in sd if re.fullmatch(r"upsample\.\d+\.weight", key)]
        width = int(sd["conv_before_upsample.0.weight"].shape[0])
        scale = math.prod(math.isqrt(int(sd[key].shape[0]) // width) for key in stages)
    elif "upsample.0.weight" in sd:
        upsampler = "pixelshuffledirect"
        scale = math.isqrt(int(sd["upsample.0.weight"].shape[0]) // in_ch)
    else:
        upsampler, scale = "conv", 1

    block = "layers.0.layers.0.ll_branch."
    hidden = int(sd[block + "convffn1.fc1.weight"].shape[0])
    mlp_ratio = hidden / embed_dim
    if int(mlp_ratio * embed_dim) < hidden:
        mlp_ratio = math.nextafter(mlp_ratio, math.inf)
    tokens, rank = (int(n) for n in sd[block + "assm.embeddingB.weight"].shape)
    return {
        "scale": scale,
        "in_chans": in_ch,
        "embed_dim": embed_dim,
        "d_state": int(sd[block + "assm.selectiveScan.A_logs"].shape[1]),
        "depths": list(depths),
        "num_heads": list(num_heads),
        "window_size": math.isqrt(int(sd["relative_position_index_SA"].shape[0])),
        "inner_rank": rank,
        "num_tokens": tokens,
        "convffn_kernel_size": int(sd[block + "convffn1.dwconv.depthwise_conv.0.weight"].shape[-1]),
        "mlp_ratio": mlp_ratio,
        "qkv_bias": block + "wqkv.bias" in sd,
        "patch_norm": "patch_embed.norm.weight" in sd,
        "upsampler": upsampler,
        "resi_connection": "1conv" if "conv_after_body.weight" in sd else "3conv",
    }


def ucan_kwargs(sd) -> dict:
    """Rebuild the UCAN geometry from tensor shapes and the shared block layout."""
    embed_dim, in_chans = map(int, sd["conv_first.weight"].shape[:2])
    group = "rg_1.residual_group."
    first_block = group + "blocks.0."
    window_rows, heads = sd[first_block + "win_mhsa.relative_position_bias_table.weight"].shape
    hidden = int(sd[group + "sgfn1.fc1.weight"].shape[0])
    ratio = hidden / embed_dim
    if int(embed_dim * ratio) < hidden:
        ratio = math.nextafter(ratio, math.inf)

    if "conv_before_upsample.0.weight" in sd:
        upsampler = "pixelshuffle"
        head_convs = [v.shape for k, v in sd.items() if re.fullmatch(r"upsample\.\d+\.weight", k)]
        scale = math.prod(math.isqrt(out_ch // in_ch) for out_ch, in_ch, *_ in head_convs)
    elif "upsample.0.weight" in sd:
        upsampler = "pixelshuffledirect"
        scale = math.isqrt(sd["upsample.0.weight"].shape[0] // in_chans)
    else:
        upsampler, scale = None, 1

    return {
        "scale": scale,
        "in_chans": in_chans,
        "embed_dim": embed_dim,
        "window_size": (math.isqrt(window_rows) + 1) // 2,
        "mhsa_num_heads": heads,
        "dfl_num_heads": sd[first_block + "l_attn.pos_emb.sin_coef"].shape[0],
        "depth": sum(k.startswith(group + "blocks.") and k.endswith(".scale1") for k in sd),
        "conv_depth": sum(k.startswith(group + "block_merge.") and k.endswith(".weight") for k in sd),
        "mlp_ratio": ratio,
        "patch_norm": "patch_embed.norm.weight" in sd,
        "resi_connection": "1conv" if "conv_after_body.weight" in sd else "3conv",
        "upsampler": upsampler,
        "group_ids": tuple(sorted(int(k.split(".")[0][3:]) for k in sd
                                  if re.fullmatch(r"rg_\d+\.esa\.conv1\.weight", k))),
    }
def lsm_kwargs(sd) -> dict:
    """Recover the reconstruction head and training-time buffer shapes."""
    embed_dim, in_chans = map(int, sd["conv_first.weight"].shape[:2])
    lightweight = "conv_last.weight" not in sd
    if lightweight:
        scale = math.isqrt(int(sd["upsample.0.weight"].shape[0]) // in_chans)
    else:
        num_feat = int(sd["conv_before_upsample.0.weight"].shape[0])
        scale = 4 if "upsample.2.weight" in sd else math.isqrt(
            int(sd["upsample.0.weight"].shape[0]) // num_feat
        )

    depths = {}
    for key in sd:
        match = re.fullmatch(r"layers\.(\d+)\.blocks\.\d+\.gamma", key)
        if match:
            group = int(match[1])
            depths[group] = depths.get(group, 0) + 1
    default_heads = 4 if lightweight else 5
    num_heads = []
    for group in sorted(depths):
        branch_heads = int(sd[f"layers.{group}.blocks.0.attn.attns.0.pos.pos3.2.bias"].shape[0])
        num_heads.append(default_heads if branch_heads == default_heads // 2 else 2 * branch_heads)

    block = "layers.0.blocks.0."
    branch = block + "attn.attns.0."
    # For an h×w window, these two buffers have hw tokens and (2h-1)(2w-1) offsets.
    area = int(sd[branch + "relative_position_index"].shape[0])
    offsets = int(sd[branch + "rpe_biases"].shape[0])
    side_sum = (4 * area + 1 - offsets) // 2
    side_difference = math.isqrt(side_sum**2 - 4 * area)
    split_size = [(side_sum - side_difference) // 2, (side_sum + side_difference) // 2]
    mask = next((sd[key] for key in sd if key.endswith(".attn.attn_mask_0")), None)
    img_size = math.isqrt(int(mask.shape[0]) * area) if mask is not None else 64

    hidden_dim = int(sd[block + "mlp.fc1.weight"].shape[0])
    mlp_ratio = hidden_dim / embed_dim
    if int(mlp_ratio * embed_dim) < hidden_dim:
        mlp_ratio = math.nextafter(mlp_ratio, math.inf)
    lru = "layers.0.blocks.1."
    kwargs = {
        "scale": scale, "in_chans": in_chans, "embed_dim": embed_dim,
        "depth": [depths[group] for group in sorted(depths)], "num_heads": num_heads,
        "d_state": int(sd[lru + "lru.lru_core.nu_log"].shape[0]),
        "num_tokens": int(sd[lru + "embedding.weight"].shape[0]),
        "legacy_gamma_skip": lru + "lru.gamma_skip" in sd,
        "mlp_ratio": mlp_ratio, "qkv_bias": block + "attn.qkv.bias" in sd,
        "split_size": split_size, "img_size": img_size,
        "resi_connection": "1conv" if "conv_after_body.weight" in sd else "3conv",
    }
    if not lightweight:
        kwargs["num_feat"] = num_feat
    return kwargs


def motsr_kwargs(sd) -> dict:
    """MoTSR (xyether, MoSRv2 backbone). Only scale 2 / RGB / unshuffle head exist."""
    dim = int(sd["gblocks.1.weight"].shape[0])
    tail = None
    for k, v in sd.items():
        m = re.fullmatch(r"gblocks\.(\d+)\.weight", k)
        if m and tuple(v.shape) == (2 * dim, dim, 3, 3):
            tail = int(m.group(1))
            break
    n_block = (tail - 2) if tail is not None else 24
    hidden = int(sd["gblocks.2.fc2.weight"].shape[1])
    kw = {
        "scale": 2,
        "dim": dim,
        "n_block": n_block,
        "expansion_ratio": hidden / dim,
        "rms_norm": "gblocks.2.norm.scale" in sd,
        "temporal_dim": int(sd["temporal.compress.weight"].shape[0]),
        "feedback_dim": int(sd["feedback.0.weight"].shape[0]),
    }
    meta = sd.get("to_img.MetaUpsample")
    if meta is not None and hasattr(meta, "tolist"):
        kw["mid_dim"] = int(meta.tolist()[5])
    return kw


# Order of WireSR's SampleMods3 Literal — MetaUpsample stores an index into it.
_WIRESR_UPSAMPLERS = ["conv", "pixelshuffledirect", "pixelshuffle", "nearest+conv",
                      "dysample", "transpose+conv", "lda", "pa_up"]


def wiresr_kwargs(sd) -> dict:
    """Port of the author's spandrel WireSRArch.load() (spandrel2.zip)."""
    _ver, up_idx, internal_scale, dim, out_ch, mid_dim, _grp = [int(v) for v in sd["upsampler.MetaUpsample"].tolist()]
    if "conv_first.1.weight" in sd:
        unshuffle_mod = True
        in_ch = out_ch
        unshuffle = math.isqrt(int(sd["conv_first.1.weight"].shape[1]) // in_ch)
        scale = 4 // unshuffle
    else:
        unshuffle_mod = False
        in_ch = int(sd["conv_first.weight"].shape[1])
        scale = internal_scale
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    attn_every, ca_heads = 0, 4
    for i in range(n_blocks):
        if f"blocks.{i}.ca.qkv.weight" in sd:
            attn_every = i + 1
            ca_heads = int(sd[f"blocks.{i}.ca.temp"].shape[0])
            break
    return {
        "scale": scale, "in_ch": in_ch, "out_ch": out_ch, "dim": dim, "n_blocks": n_blocks,
        "stripe_kernel": int(sd["blocks.0.mix.stripe_h.weight"].shape[3]),
        "diag_kernel": int(sd["blocks.0.mix.diag_m.weight"].shape[2]),
        "square_kernel": int(sd["blocks.0.mix.square.weight"].shape[2]),
        "expansion": int(sd["blocks.0.ffn.net.0.weight"].shape[0]) / dim,
        "attn_every": attn_every, "ca_heads": ca_heads,
        "upsampler": _WIRESR_UPSAMPLERS[up_idx], "mid_dim": mid_dim,
        "unshuffle_mod": unshuffle_mod,
    }


def _tfdat_common(sd, conv_first_key: str) -> dict:
    """Hyperparameters shared by TFDAT v1/v2 (FDAT backbone + UniUpsampleV3)."""
    embed_dim = int(sd[conv_first_key].shape[0])
    in_flat = int(sd[conv_first_key].shape[1])
    meta = [int(v) for v in sd["upsampler.MetaUpsample"].tolist()] if "upsampler.MetaUpsample" in sd else None
    out_ch = meta[4] if meta else 3
    # scale <= 2 runs on pixel_unshuffle'd input (4 // scale) with an internal x4
    # upsampler: MetaUpsample then stores 4, not the real scale.
    if in_flat > out_ch:
        unshuffle = math.isqrt(in_flat // out_ch)
        scale = 4 // unshuffle
        in_ch = in_flat // unshuffle ** 2
    else:
        in_ch = in_flat
        scale = meta[2] if meta else 4
    n_groups = len({k.split(".")[1] for k in sd if k.startswith("groups.")})
    blocks = sorted({int(k.split(".")[3]) for k in sd if k.startswith("groups.0.blocks.")})
    kinds = ["spatial" if f"groups.0.blocks.{b}.attn.bias" in sd else "channel" for b in blocks]
    pattern = kinds
    for n in range(1, len(kinds) + 1):
        if len(kinds) % n == 0 and kinds == kinds[:n] * (len(kinds) // n):
            pattern = kinds[:n]
            break
    num_heads, window_size = 4, 8
    for b, k in zip(blocks, kinds):
        if k == "spatial":
            bias = sd[f"groups.0.blocks.{b}.attn.bias"]
            num_heads, window_size = int(bias.shape[0]), math.isqrt(int(bias.shape[1]))
            break
        num_heads = int(sd[f"groups.0.blocks.{b}.attn.temp"].shape[0])
    b0 = f"groups.0.blocks.{blocks[0]}."
    kw = {
        "num_in_ch": in_ch, "num_out_ch": out_ch, "scale": scale, "embed_dim": embed_dim,
        "num_groups": n_groups, "depth_per_group": len(blocks) // len(pattern),
        "num_heads": num_heads, "window_size": window_size,
        "ffn_expansion_ratio": int(sd[b0 + "ffn.fc1.weight"].shape[0]) / embed_dim,
        "aim_reduction_ratio": embed_dim // int(sd[b0 + "inter.cg.1.weight"].shape[0]),
        "group_block_pattern": pattern,
    }
    if meta:
        kw["upsampler_type"] = _WIRESR_UPSAMPLERS[meta[1]]
        kw["mid_dim"] = meta[5]
    return kw


def fdat_rd_kwargs(sd) -> dict:
    """Port of the author's spandrel FDATRDArch.load() (stinkybread/FDAT-RD)."""
    _v, up_idx, scale, embed_dim, out_ch, mid_dim, _g = [int(v) for v in sd["upsampler.MetaUpsample"].tolist()]
    if "conv_first.1.weight" in sd:
        in_ch = out_ch
        scale = 4 // math.isqrt(int(sd["conv_first.1.weight"].shape[1]) // in_ch)
        unshuffle_mod = True
    else:
        in_ch = int(sd["conv_first.weight"].shape[1])
        unshuffle_mod = False
    n_groups = len({k.split(".")[1] for k in sd if k.startswith("groups.")})
    n_blocks = len({k.split(".")[3] for k in sd if k.startswith("groups.0.blocks.")})

    def btype(i):
        b = f"groups.0.blocks.{i}.attn."
        if b + "dictionary" in sd:
            return "dictionary"
        if b + "temp" in sd:
            return "channel"
        return "spatial"

    types = [btype(i) for i in range(n_blocks)]
    period = next(p for p in range(1, n_blocks + 1)
                  if n_blocks % p == 0 and all(types[i] == types[i % p] for i in range(n_blocks)))
    d_idx = types.index("dictionary")
    return {
        "num_in_ch": in_ch, "num_out_ch": out_ch, "scale": scale, "embed_dim": embed_dim,
        "num_groups": n_groups, "depth_per_group": n_blocks // period,
        "num_heads": int(sd["groups.0.blocks.0.attn.rel_pos_bias"].shape[0]),
        "split_size": (10, 30),  # not stored in the weights; the arch only accepts (10, 30)
        "num_dict_tokens": int(sd[f"groups.0.blocks.{d_idx}.attn.dictionary"].shape[0]),
        "ffn_expansion_ratio": int(sd["groups.0.blocks.0.ffn.fc1.weight"].shape[0]) / embed_dim,
        "aim_reduction_ratio": embed_dim // int(sd["groups.0.blocks.0.inter.cg.1.weight"].shape[0]),
        "group_block_pattern": types[:period],
        "upsampler_type": _WIRESR_UPSAMPLERS[up_idx], "mid_dim": mid_dim,
        "unshuffle_mod": unshuffle_mod,
    }


def fdat_rd3_kwargs(sd) -> dict:
    """Rebuild native RD3 checkpoints using the author's spandrel detection rules."""
    _, stem_id, _ = sd["MetaFDATRD3"].tolist()
    stem = ("resize", "unshuffle")[int(stem_id)]
    factor = 4 if stem == "resize" else 2
    embed_dim, packed_ch = sd["conv_first.1.weight"].shape[:2]
    num_in_ch, remainder = divmod(packed_ch, factor ** 2)
    if remainder:
        raise ValueError(f"FDAT-RD3: {packed_ch} packed channels for stem {stem!r}")

    blocks = "groups.0.blocks."
    num_groups = len({k.split(".")[1] for k in sd if k.startswith("groups.")})
    num_blocks = len({k.split(".")[3] for k in sd if k.startswith(blocks)})

    def block_type(i):
        prefix = f"{blocks}{i}.attn."
        if prefix + "dictionary" in sd:
            return "dictionary"
        if prefix + "temp" in sd:
            return "channel"
        return "spatial"

    types = [block_type(i) for i in range(num_blocks)]
    period = next(p for p in range(1, num_blocks + 1)
                  if num_blocks % p == 0 and types == types[:p] * (num_blocks // p))
    spatial = f"{blocks}{types.index('spatial')}."
    dictionary = f"{blocks}{types.index('dictionary')}.attn.dictionary"
    kw = {
        "scale": 2, "stem": stem, "num_in_ch": num_in_ch,
        "num_out_ch": sd["upsampler.3.weight"].shape[0], "embed_dim": embed_dim,
        "num_groups": num_groups, "depth_per_group": num_blocks // period,
        "num_heads": sd[spatial + "attn.rel_pos_bias"].shape[0], "split_size": (10, 30),
        "num_dict_tokens": sd[dictionary].shape[0], "group_block_pattern": types[:period],
        "ffn_expansion_ratio": sd[blocks + "0.ffn.fc1.weight"].shape[0] / embed_dim,
        "aim_reduction_ratio": embed_dim // sd[spatial + "inter.cg.1.weight"].shape[0],
    }
    if stem == "resize" and "pre.MetaResize" in sd:
        # Legacy resize marker: [scale, B, C]. RD3 adds a kernel ID after scale.
        _, *params = sd["pre.MetaResize"].tolist()
        if len(params) == 2:
            params.insert(0, 0)
        kernel_id, p1, p2 = params
        kernel = ("bicubic", "spline16", "spline36", "spline64", "lanczos")[int(kernel_id)]
        if kernel == "lanczos":
            kw.update(resize_kernel=kernel, lanczos_taps=int(p1))
        elif kernel == "bicubic":
            if abs(p1 - 1 / 3) < 1e-6 and abs(p2 - 1 / 3) < 1e-6:
                # The checkpoint stores the recipe coefficients in float32.
                p1 = p2 = 1 / 3
            kw.update(resize_kernel=kernel, bicubic_b=p1, bicubic_c=p2)
        else:
            kw["resize_kernel"] = kernel
    return kw


# WSR presets (width, Halo attention): the registered factories carry the rest.
_WSR_PRESETS = {(64, True): "wsr", (32, True): "wsr_compact", (32, False): "wsr_ultracompact",
                (16, False): "wsr_superultracompact", (8, False): "wsr_mobile"}


def wsr_kwargs(sd) -> dict:
    width = int(sd["stem.sk.weight"].shape[0])
    attn = "attention.query.weight" in sd
    return {"scale": _pixelshuffle_scale(sd, "reconstruct.weight", 1),
            "preset": _WSR_PRESETS.get((width, attn), "wsr" if attn else "wsr_ultracompact")}


# DUAL presets by trunk width; Light = XS geometry + PixelUnshuffle2 input packing.
_DUAL_PRESETS = {128: "dual_xs", 160: "dual_s", 192: "dual_m", 224: "dual_l", 256: "dual_xl"}


def spanf3_kwargs(sd) -> dict:
    """SPANF3: width from conv_cat, depth from the block count. unshuffle_mod (2x / 1x)
    packs the input with PixelUnshuffle(4 // scale) and always upsamples x4 inside."""
    fc = int(sd["conv_cat.weight"].shape[0])
    nb = len({k.split(".")[0] for k in sd if re.match(r"^block_\d+\.", k)})
    unshuffle = "conv_1.1.sk.weight" in sd
    in_ch = int(sd["conv_1.1.sk.weight" if unshuffle else "conv_1.sk.weight"].shape[1])
    up_in = int(round(math.sqrt(int(sd["to_pixel.sk.weight"].shape[0]) / 3)))
    if unshuffle:
        u = int(round(math.sqrt(in_ch / 3)))
        scale = max(1, 4 // max(1, u))
    else:
        scale = up_in
    return {"feature_channels": fc, "num_blocks": nb, "scale": scale, "unshuffle_mod": unshuffle}


def dual_kwargs(sd) -> dict:
    width = int(sd["stem.sequential.reduce.weight"].shape[0])
    light = int(sd["stem.direct.expand.weight"].shape[1]) == 12
    # The tail grows with the internal scale: 2 entries at 1x, +1 per doubling.
    n_tail = len({k.split(".")[1] for k in sd if k.startswith("tail.")})
    internal = 2 ** max(0, n_tail - 2)
    return {"scale": max(1, internal // (2 if light else 1)),
            "preset": "dual_light" if light else _DUAL_PRESETS.get(width, "dual_xs")}


def tfdat_kwargs(sd) -> dict:
    kw = _tfdat_common(sd, "conv_first.weight")
    kw["flow_base_ch"] = int(sd["flow_net.enc.0.weight"].shape[0])
    kw["clip_size"] = 5  # v1 averages the warped neighbours: not stored in the weights
    return kw


def tfdatv2_kwargs(sd) -> dict:
    kw = _tfdat_common(sd, "conv_first.0.weight")
    kw["flow_base_ch"] = int(sd["flow_net.enc1.0.weight"].shape[0])
    kw["clip_size"] = int(sd["temporal_fusion.fuse.0.weight"].shape[1]) // kw["embed_dim"]
    return kw


def _heart_scale(sd, num_feat) -> int:
    ups = sorted(int(m.group(1)) for k in sd
                 for m in [re.fullmatch(r"upsample\.(\d+)\.weight", k)] if m)
    if not ups:
        return 1
    first_out = int(sd[f"upsample.{ups[0]}.weight"].shape[0])
    if first_out == 9 * num_feat:
        return 3
    return 2 ** len(ups)


def heart_kwargs(sd) -> dict:
    embed_dim = int(sd["conv_first.weight"].shape[0])
    in_chans = int(sd["conv_first.weight"].shape[1])
    layer_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("layers.")})
    depths, num_heads = [], []
    attn_idx = []
    rank = rib_hidden_dim = rib_n_freqs = None
    for li in layer_ids:
        pre = f"layers.{li}.residual_group.blocks."
        blocks = sorted({int(k[len(pre):].split(".")[0]) for k in sd if k.startswith(pre)})
        depths.append(len(blocks))
        heads = None
        for b in blocks:
            q = sd.get(f"{pre}{b}.attn.to_q")
            if q is not None:
                if li == layer_ids[0]:
                    attn_idx.append(b)
                if heads is None:
                    heads = int(q.shape[0])
                    rank = int(q.shape[2])
                    rib_hidden_dim = int(q.shape[1])
                    rib_n_freqs = (int(sd[f"{pre}{b}.attn.to_hidden"].shape[0]) - 2) // 4
        num_heads.append(heads if heads is not None else 6)
    attention_freq = (attn_idx[1] - attn_idx[0]) if len(attn_idx) > 1 else max(1, depths[0])

    b0 = f"layers.{layer_ids[0]}.residual_group.blocks.0."
    compress_ratio = embed_dim // int(sd[b0 + "conv_block.cab.0.weight"].shape[0])
    squeeze_factor = embed_dim // int(sd[b0 + "conv_block.cab.3.attention.1.weight"].shape[0])
    mlp_ratio = int(sd[b0 + "mlp.fc1.weight"].shape[0]) / embed_dim
    num_feat = int(sd["conv_before_upsample.0.weight"].shape[0])
    kw = {
        "scale": _heart_scale(sd, num_feat),
        "in_chans": in_chans,
        "embed_dim": embed_dim,
        "depths": depths,
        "num_heads": num_heads,
        "compress_ratio": compress_ratio,
        "squeeze_factor": squeeze_factor,
        "mlp_ratio": mlp_ratio,
        "num_feat": num_feat,
        "attention_freq": attention_freq,
        "ape": "absolute_pos_embed" in sd,
        "patch_norm": "patch_embed.norm.weight" in sd,
        "resi_connection": "1conv" if f"layers.{layer_ids[0]}.conv.weight" in sd else "identity",
    }
    if rank is not None:
        kw.update(rank=rank, rib_hidden_dim=rib_hidden_dim, rib_n_freqs=rib_n_freqs)
    return kw


_CHECKPOINT_VALUE_KEYS = {"MetaFDATRD3", "pre.MetaResize"}


class _Shape:
    __slots__ = ("shape",)

    def __init__(self, shape):
        self.shape = tuple(shape)


def shapes_from_file(path: str) -> dict:
    """{name: object with .shape} without torch — enough for detect()/*_kwargs().
    safetensors: header only (the frozen GUI has no torch). .pth: needs torch."""
    if path.lower().endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="np") as f:
            return {k: (f.get_tensor(k) if k.endswith("MetaUpsample") or k in _CHECKPOINT_VALUE_KEYS
                        else _Shape(f.get_slice(k).get_shape())) for k in f.keys()}
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("params_ema", "params_g", "params", "model", "state_dict"):
        if isinstance(ck, dict) and isinstance(ck.get(key), dict):
            ck = ck[key]
            break
    return {k: (v if k.endswith("MetaUpsample") or k in _CHECKPOINT_VALUE_KEYS else _Shape(v.shape))
            for k, v in ck.items() if hasattr(v, "shape")}


_KWARGS = {"heart": "heart_kwargs", "nerve": "nerve_kwargs", "pulse": "pulse_kwargs",
           "spanv2": "spanv2_kwargs", "spanv2_f48": "spanv2_kwargs", "dwmamba": "dwmamba_kwargs",
           "ucan": "ucan_kwargs", "ucan_l": "ucan_kwargs",
           **dict.fromkeys(LSM_ARCHS, "lsm_kwargs"),
           "motsr": "motsr_kwargs",
           "wiresr": "wiresr_kwargs", "tfdat": "tfdat_kwargs", "tfdatv2": "tfdatv2_kwargs",
           "fdat_rd": "fdat_rd_kwargs", "fdat_rd3": "fdat_rd3_kwargs", "scunet_aaf6aa": "scunet_aaf6aa_kwargs",
           "wsr": "wsr_kwargs", "dual": "dual_kwargs", "spanf3": "spanf3_kwargs"}


def describe_state(arch: str, sd) -> dict | None:
    """kwargs for an already-detected arch (sd may hold real tensors or _Shape)."""
    fn = _KWARGS.get(arch)
    return globals()[fn](sd) if fn else None


def describe(path: str):
    """(arch, kwargs) for a file whose arch is handled here, else (None, None)."""
    sd = shapes_from_file(path)
    arch = detect(sd)
    if arch == "heart":
        return arch, heart_kwargs(sd)
    if arch == "nerve":
        return arch, nerve_kwargs(sd)
    if arch == "pulse":
        return arch, pulse_kwargs(sd)
    if arch in NTIRE_ARCHS:
        return arch, describe_state(arch, sd)
    if arch in ("ucan", "ucan_l"):
        return arch, ucan_kwargs(sd)
    if arch in LSM_ARCHS:
        return arch, lsm_kwargs(sd)
    if arch == "motsr":
        return arch, motsr_kwargs(sd)
    if arch == "wiresr":
        return arch, wiresr_kwargs(sd)
    if arch == "fdat_rd":
        return arch, fdat_rd_kwargs(sd)
    if arch == "fdat_rd3":
        return arch, fdat_rd3_kwargs(sd)
    if arch == "tfdat":
        return arch, tfdat_kwargs(sd)
    if arch == "tfdatv2":
        return arch, tfdatv2_kwargs(sd)
    if arch == "wsr":
        return arch, wsr_kwargs(sd)
    if arch == "dual":
        return arch, dual_kwargs(sd)
    if arch == "spanf3":
        return arch, spanf3_kwargs(sd)
    return None, None


def spanplus_kwargs(sd) -> dict:
    """SPANPlus (traiNNer-redux) — spanplus / _s / _st / _sts differ by feature_channels,
    blocks and upsampler; all three are readable from the keys and shapes."""
    fc_t = sd.get("feats.0.eval_conv.weight", sd.get("feats.0.sk.weight"))
    fc = int(fc_t.shape[0]) if fc_t is not None else 48
    spabs = sorted({int(k.split(".")[1]) for k in sd if re.match(r"^feats\.[1-9]\d*\.", k)})
    blocks = [len({k.split(".")[3] for k in sd if k.startswith(f"feats.{i}.block_n.")})
              for i in spabs] or [4]
    if "upsampler.offset.weight" in sd:
        # DySample: offset out = 2 * groups(4) * scale^2
        ch = int(sd["upsampler.offset.weight"].shape[0])
        up, scale = "dys", int(round(math.sqrt(ch / 8)))
    elif "upsampler.0.weight" in sd:
        up, scale = "ps", _pixelshuffle_scale(sd, "upsampler.0.weight", 4)
    else:
        up, scale = "conv", 1
    return {"feature_channels": fc, "blocks": blocks, "upsampler": up, "scale": scale}


def scunet_aaf6aa_kwargs(sd) -> dict:
    """Same rule as SCUNet_aaf6aa(state=...): 2 ** (number of up-convs - 1)."""
    n = len([k for k in sd if re.match(r"m_upsample\.0\.up\.[0-9]+\.weight", k)])
    return {"scale": 2 ** max(0, n - 1)}


def build(arch: str, state_dict):
    """Instantiate + strict-load HEART/NERVE. Needs traiNNer-redux (master) importable.
    Returns (model, scale, kwargs)."""
    if arch == "dat_iln":
        return _build_dat_iln(state_dict)
    if arch == "scunet_aaf6aa":
        from traiNNer.archs.scunet_aaf6aa_arch import SCUNet_aaf6aa
        model = SCUNet_aaf6aa(state=state_dict)   # the class reads its own config from it
        model.load_state_dict(dict(state_dict), strict=True)
        return model, int(model.scale), {"scale": int(model.scale)}
    if arch == "spanplus":
        from traiNNer.archs.spanplus_arch import SpanPlus
        kw = spanplus_kwargs(state_dict)
        model = SpanPlus(feature_channels=kw["feature_channels"], blocks=kw["blocks"],
                         upscale=kw["scale"], upsampler=kw["upsampler"])
        model.load_state_dict(dict(state_dict), strict=True)
        return model, kw["scale"], kw
    if arch == "spanf3":
        from traiNNer.archs.spanf3_arch import spanf3
        kw = spanf3_kwargs(state_dict)
        model = spanf3(**kw)
        model.load_state_dict(dict(state_dict), strict=True)
        return model, kw["scale"], kw
    if arch in ("wsr", "dual"):
        # Rift73 archs: preset factories (geometry not all readable from the shapes).
        try:
            import importlib
            mod = importlib.import_module(f"traiNNer.archs.{arch}_arch")
        except ImportError:
            raise RuntimeError(
                tr(
                    f"{arch.upper()} reconnu, mais le fichier de son architecture est absent de cette installation (réinstallez l'app).",
                    f"{arch.upper()} detected, but its architecture file is missing. Reinstall the app.",
                ))
        kw = wsr_kwargs(state_dict) if arch == "wsr" else dual_kwargs(state_dict)
        extra = {"use_checkpoint": False} if arch == "dual" else {}
        model = getattr(mod, kw["preset"])(scale=kw["scale"], **extra)
        model.load_state_dict(dict(state_dict), strict=True)
        return model, kw["scale"], kw
    if arch == "pulse":
        try:
            from traiNNer.archs.pulse_arch import PULSE
        except ImportError:
            raise RuntimeError(
                tr(
                    "PULSE reconnu, mais le fichier de son architecture est absent de cette installation (réinstallez l'app).",
                    "PULSE detected, but its architecture file is missing. Reinstall the app.",
                ))
        kw = pulse_kwargs(state_dict)
        model = PULSE(in_ch=kw["in_ch"], out_ch=kw["out_ch"], dim=kw["dim"],
                      n_blocks=kw["n_blocks"], upscale=kw["scale"])
        model.load_state_dict(dict(state_dict), strict=True)
        return model, kw["scale"], kw
    if arch in LSM_ARCHS:
        try:
            import traiNNer.archs.lsm_arch as lsm_arch
        except ModuleNotFoundError as error:
            if error.name != "traiNNer.archs.lsm_arch":
                raise
            # The Converter also runs before a first training/inference injection.
            from src.core.custom_archs import lsm_arch
        kw = lsm_kwargs(state_dict)
        model = getattr(lsm_arch, arch)(**kw)
        model.load_state_dict(state_dict, strict=True)
        return model, kw["scale"], kw
    if arch in NTIRE_ARCHS:
        from importlib import import_module

        module = "dwmamba_arch" if arch == "dwmamba" else "spanv2_arch"
        try:
            arch_module = import_module(f"traiNNer.archs.{module}")
        except ModuleNotFoundError as exc:
            if exc.name != f"traiNNer.archs.{module}" or not __package__:
                raise
            # Converter can load these before the engine has received the custom archs.
            arch_module = import_module(f".custom_archs.{module}", package=__package__)
        factory = getattr(arch_module, arch)
        kw = describe_state(arch, state_dict)
    elif arch in ("ucan", "ucan_l"):
        from importlib import import_module

        try:
            ucan_arch = import_module("traiNNer.archs.ucan_arch")
        except ModuleNotFoundError as exc:
            # Converter can run before Quick Upscale or training has injected UCAN.
            if exc.name != "traiNNer.archs.ucan_arch" or not __package__:
                raise
            from .custom_archs import ucan_arch
        factory = getattr(ucan_arch, arch)
        kw = ucan_kwargs(state_dict)
    elif arch == "nerve":
        from traiNNer.archs.nerve_arch import nerve as factory
        kw = nerve_kwargs(state_dict)
    elif arch == "heart":
        from traiNNer.archs.heart_arch import heart as factory
        kw = heart_kwargs(state_dict)
    elif arch == "motsr":
        from traiNNer.archs.motsr_arch import motsr as factory
        kw = motsr_kwargs(state_dict)
    elif arch == "wiresr":
        try:
            from traiNNer.archs.wiresr_arch import wiresr as factory
        except ImportError:
            raise RuntimeError(
                tr(
                    "WireSR reconnu, mais le fichier de son architecture est absent de cette installation (réinstallez l'app).",
                    "WireSR detected, but its architecture file is missing. Reinstall the app.",
                ))
        kw = wiresr_kwargs(state_dict)
    elif arch == "fdat_rd":
        try:
            from traiNNer.archs.fdat_rd_arch import FDATRD as factory
        except ImportError:
            raise RuntimeError(
                tr(
                    "FDAT-RD reconnu, mais le fichier de son architecture est absent de cette installation (réinstallez l'app).",
                    "FDAT-RD detected, but its architecture file is missing. Reinstall the app.",
                ))
        kw = fdat_rd_kwargs(state_dict)
    elif arch == "fdat_rd3":
        try:
            from traiNNer.archs.fdat_rd3_arch import FDATRD3 as factory
        except ModuleNotFoundError as exc:
            if exc.name != "traiNNer.archs.fdat_rd3_arch" or not __package__:
                raise
            # The converter can run before training or Quick Upscale copies custom archs.
            from .custom_archs.fdat_rd3_arch import FDATRD3 as factory
        kw = fdat_rd3_kwargs(state_dict)
    elif arch in ("tfdat", "tfdatv2"):
        # Both classes force strict=False in their own load_state_dict (to accept FDAT
        # pretrains) — check the key sets ourselves so a wrong rebuild never loads silently.
        if arch == "tfdat":
            from traiNNer.archs.tfdat_arch import TFDAT as factory
            kw = tfdat_kwargs(state_dict)
        else:
            from traiNNer.archs.tfdatv2_arch import TFDAT as factory
            kw = tfdatv2_kwargs(state_dict)
        model = factory(**kw)
        own = set(model.state_dict()) - {"upsampler.MetaUpsample"}
        ckpt = set(state_dict) - {"upsampler.MetaUpsample"}
        if own != ckpt:
            raise RuntimeError(tr(
                f"{arch.upper()} : reconstruction incomplète — manquantes "
                f"{sorted(own - ckpt)[:3]}, inattendues {sorted(ckpt - own)[:3]}",
                f"{arch.upper()}: incomplete reconstruction — missing {sorted(own - ckpt)[:3]}, unexpected {sorted(ckpt - own)[:3]}",
            ))
        model.load_state_dict(dict(state_dict))
        bad = [k for k, v in model.state_dict().items()
               if k in state_dict and tuple(v.shape) != tuple(state_dict[k].shape)]
        if bad:
            raise RuntimeError(tr(f"{arch.upper()} : formes incompatibles {bad[:3]}", f"{arch.upper()}: incompatible shapes {bad[:3]}"))
        return model, kw["scale"], kw
    else:
        raise ValueError(tr(f"arch non gérée par arch_infer : {arch}", f"Architecture not supported by arch_infer: {arch}"))
    model = factory(**kw)
    model.load_state_dict(state_dict, strict=True)
    return model, kw["scale"], kw
