"""DWMamba by WMESR (team 12, NTIRE 2026 Efficient Super-Resolution).

Adapted from models/team12_DWMamba.py in Amazingren/NTIRE2026_ESR.
Copyright (c) 2026 BinRen. MIT, see licenses/NTIRE2026_ESR-MIT.txt.
"""

import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from traiNNer.utils.registry import ARCH_REGISTRY


@lru_cache(maxsize=1)
def _load_cuda_scan():
    try:
        from mamba_ssm import selective_scan_fn
    except (ImportError, OSError):
        return None
    return selective_scan_fn


def _affine_prefix(decay, update):
    """All states of x[t] = decay[t] * x[t-1] + update[t], starting at zero."""
    length = update.shape[-1]
    if length == 1:
        return torch.addcmul(update, decay, torch.zeros_like(update))
    # Compose adjacent affine maps, scan the pairs, then recover the even positions.
    # Halving the sequence each time keeps work linear and avoids a loop per pixel.
    even_decay, odd_decay = decay[..., ::2], decay[..., 1::2]
    even_update, odd_update = update[..., ::2], update[..., 1::2]
    pair_states = _affine_prefix(
        odd_decay * even_decay[..., :length // 2],
        odd_update + odd_decay * even_update[..., :length // 2],
    )
    preceding = F.pad(pair_states, (1, 0))[..., :even_update.shape[-1]]
    even_states = even_update + even_decay * preceding
    if length % 2:
        pair_states = F.pad(pair_states, (0, 1))
    return torch.stack((even_states, pair_states), dim=-1).flatten(-2)[..., :length]


def _selective_scan_torch(u, delta, a, b, c, skip, delta_bias):
    """DWMamba uses real state matrices and one shared B/C group."""
    delta = F.softplus(delta + delta_bias[:, None])
    decay = torch.exp(delta.unsqueeze(2) * a.unsqueeze(-1))
    update = (delta * u).unsqueeze(2) * b
    states = _affine_prefix(decay, update)
    return (states * c).sum(dim=2) + u * skip[:, None]


def _selective_scan(u, delta, a, b, c, skip, delta_bias):
    # The app's bundled mamba_ssm wheel also targets sm_61 (GTX 10xx), like MambaIR:
    # try it on every CUDA GPU and fall back to the PyTorch scan when it has no image.
    if u.is_cuda:
        scan = _load_cuda_scan()
        if scan is not None:
            try:
                return scan(u, delta, a, b, c, skip, delta_bias=delta_bias, delta_softplus=True)
            except RuntimeError as error:
                if not any(message in str(error) for message in ("no kernel image", "invalid device function")):
                    raise
    return _selective_scan_torch(u, delta, a, b, c, skip, delta_bias)


def _symmetric_indices(length, padded_length, device):
    positions = torch.arange(padded_length, device=device).remainder(2 * length)
    return torch.minimum(positions, 2 * length - 1 - positions)


def _high_frequency_width(width):
    # One quarter of the backbone width, rounded down to a multiple of four.
    return max((width // 16) * 4, 12)


def index_reverse(index):
    positions = torch.arange(index.shape[-1], device=index.device).expand_as(index)
    return torch.empty_like(index).scatter_(1, index, positions)


def semantic_neighbor(x, index):
    dim = index.dim()
    assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)
    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)
    shuffled_x = torch.gather(x, dim=dim - 1, index=index)
    return shuffled_x


def window_partition(x, window_size):
    b, h, w, c = x.shape
    if isinstance(window_size, int):
        window_size = (window_size, window_size)

    x = x.view(b, h // window_size[0], window_size[0], w // window_size[1], window_size[1], c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], c)
    return windows


def window_reverse(windows, window_size, h, w):
    if isinstance(window_size, int):
        window_size = (window_size, window_size)

    b = int(windows.shape[0] / (h * w / window_size[0] / window_size[1]))
    x = windows.view(b, h // window_size[0], w // window_size[1], window_size[0], window_size[1], -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class DWT(nn.Module):
    def forward(self, x):
        """
        x: (B, C, H, W)
        Returns:
            LL: (B, C, H/2, W/2)
            HF: (B, 3C, H/2, W/2) - Stacked HL, LH, HH
        """
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h != 0 or pad_w != 0:
            mode = "reflect" if h > pad_h and w > pad_w else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        x_LL = x1 + x2 + x3 + x4
        x_HL = -x1 - x2 + x3 + x4
        x_LH = -x1 + x2 - x3 + x4
        x_HH = x1 - x2 - x3 + x4

        x_HF = torch.cat([x_HL, x_LH, x_HH], dim=1)
        return x_LL, x_HF


class IDWT(nn.Module):
    def forward(self, LL, HF):
        """
        LL: (B, C, H/2, W/2)
        HF: (B, 3C, H/2, W/2)
        Returns:
            x: (B, C, H, W)
        """
        b, c, h, w = LL.shape

        HL, LH, HH = torch.chunk(HF, 3, dim=1)

        x1 = (LL - HL - LH + HH)
        x2 = (LL - HL + LH - HH)
        x3 = (LL + HL - LH - HH)
        x4 = (LL + HL + LH + HH)

        y_top = torch.stack((x1, x3), dim=-1).reshape(b, c, h, w * 2)
        y_bot = torch.stack((x2, x4), dim=-1).reshape(b, c, h, w * 2)
        y = torch.stack((y_top, y_bot), dim=-2).reshape(b, c, h * 2, w * 2)

        return y / 2


class SKFF(nn.Module):
    def __init__(self, in_channels, height=3, reduction=8, bias=False):
        super().__init__()
        reduced = max(in_channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(in_channels, reduced, 1, bias=bias), nn.PReLU())
        self.fcs = nn.ModuleList(nn.Conv2d(reduced, in_channels, 1, bias=bias) for _ in range(height))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, inp_feats):
        features = torch.stack(inp_feats, dim=1)
        descriptor = self.conv_du(self.avg_pool(features.sum(dim=1)))
        attention = self.softmax(torch.stack([fc(descriptor) for fc in self.fcs], dim=1))
        return (features * attention).sum(dim=1)


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class HFBranch(nn.Module):
    """
    Detail-Preserving CNN for High Frequency Components.
    Input: HF features (B, 3C, H/2, W/2)
    Output: Processed HF features (B, 3C, H/2, W/2)
    """
    def __init__(self, in_channels, res_scale=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.se = SEBlock(in_channels, reduction=4)
        self.res_scale = nn.Parameter(torch.full((1, in_channels, 1, 1), res_scale))

    def forward(self, x):
        shortcut = x

        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        return self.se(x) * self.res_scale + shortcut


class CFI(nn.Module):
    def __init__(self, ll_dim, hf_dim):
        super().__init__()
        self.struct_conv = nn.Conv2d(ll_dim, hf_dim, 1, 1, 0)
        self.sigmoid = nn.Sigmoid()
        self.fusion = nn.Conv2d(hf_dim * 2, hf_dim, 3, 1, 1)

    def forward(self, ll_feat, hf_feat):
        ll_proj = self.struct_conv(ll_feat.contiguous())  # (B, hf_dim, H/2, W/2)
        mask = self.sigmoid(ll_proj)
        hf_gated = hf_feat * mask
        hf_out = hf_gated + self.fusion(torch.cat([hf_feat, ll_proj], dim=1))

        return hf_out


class SelectiveScan(nn.Module):
    def __init__(self, d_inner, d_state):
        super().__init__()
        self.d_state = d_state
        self.dt_rank = math.ceil(d_inner / 16)
        x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.x_proj_weight = nn.Parameter(x_proj.weight.detach().unsqueeze(0))

        dt_proj = nn.Linear(self.dt_rank, d_inner)
        init_std = self.dt_rank ** -0.5
        nn.init.uniform_(dt_proj.weight, -init_std, init_std)
        dt_min, dt_max = 0.001, 0.1
        dt = (torch.rand(d_inner) * math.log(dt_max / dt_min) + math.log(dt_min)).exp()
        with torch.no_grad():
            dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_projs_weight = nn.Parameter(dt_proj.weight.detach().unsqueeze(0))
        self.dt_projs_bias = nn.Parameter(dt_proj.bias.detach().unsqueeze(0))

        a = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_logs = nn.Parameter(a.log().repeat(d_inner, 1))
        self.A_logs._no_weight_decay = True
        self.Ds = nn.Parameter(torch.ones(d_inner))
        self.Ds._no_weight_decay = True

    def forward(self, x, prompt):
        u = x.transpose(1, 2).unsqueeze(1).contiguous()
        projection = torch.einsum("bkdl,kcd->bkcl", u, self.x_proj_weight)
        delta, b, c = projection.split((self.dt_rank, self.d_state, self.d_state), dim=2)
        delta = torch.einsum("bkrl,kdr->bkdl", delta, self.dt_projs_weight)
        c = c.float() + prompt.transpose(1, 2).unsqueeze(1)
        y = _selective_scan(
            u[:, 0].float(), delta[:, 0].contiguous().float(), -self.A_logs.float().exp(),
            b.float(), c, self.Ds.float(), self.dt_projs_bias[0].float(),
        )
        return y.transpose(1, 2).contiguous()


class ASSM(nn.Module):
    def __init__(self, dim, d_state, num_tokens=64, inner_rank=128, mlp_ratio=2.):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.d_state = d_state
        self.selectiveScan = SelectiveScan(hidden, d_state)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.in_proj = nn.Sequential(nn.Conv2d(dim, hidden, 1))
        self.CPE = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden))
        hf_dim = _high_frequency_width(dim)
        self.cpe_hf_proj = nn.Conv2d(hf_dim, hidden, 1)

        self.embeddingB = nn.Embedding(num_tokens, inner_rank)
        nn.init.uniform_(self.embeddingB.weight, -1 / num_tokens, 1 / num_tokens)
        route_dim = (dim * 2) // 3
        self.route = nn.Sequential(
            nn.Linear(dim * 2, route_dim),
            nn.GELU(),
            nn.Linear(route_dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )

        self.hf_align = nn.Sequential(
            nn.Conv2d(hf_dim, hf_dim, 3, padding=1, groups=hf_dim),
            nn.SiLU(),
            nn.Conv2d(hf_dim, dim, 1),
        )

        self.hf_gate_route = nn.Parameter(torch.zeros(dim))
        self.hf_gate_cpe = nn.Parameter(torch.zeros(1, hidden, 1, 1))

    def forward(self, x, x_size, token, x_hf):
        batch, length, channels = x.shape
        height, width = x_size
        full_embedding = self.embeddingB.weight @ token.weight
        hf = self.hf_align(x_hf).flatten(2).transpose(1, 2)
        route_input = torch.cat((x, hf * self.hf_gate_route), dim=-1)
        logits = self.route(route_input)
        if self.training:
            policy = F.gumbel_softmax(logits, hard=True, dim=-1)
        else:
            # USRS: the published model also sampled Gumbel noise at inference, so the
            # same image gave different outputs (and tiles disagreed). Eval uses the
            # noise-free hard route instead.
            policy = F.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
        prompt = (policy @ full_embedding).view(batch, length, self.d_state)
        sort_indices = policy.detach().argmax(dim=-1).argsort(dim=-1, stable=False)
        reverse_indices = index_reverse(sort_indices)

        x = x.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
        x = self.in_proj(x)
        gate_input = self.CPE(x) + self.cpe_hf_proj(x_hf) * self.hf_gate_cpe
        x = (x * torch.sigmoid(gate_input)).flatten(2).transpose(1, 2)
        semantic_x = semantic_neighbor(x, sort_indices)
        prompt = semantic_neighbor(prompt, sort_indices)
        y = self.selectiveScan(semantic_x, prompt)
        y = self.out_proj(self.out_norm(y))
        return semantic_neighbor(y, reverse_indices)


class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1, padding=(kernel_size - 1) // 2, dilation=1, groups=hidden_features),
            nn.GELU()
        )
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, rpi, mask=None):
        b_, n, c3 = qkv.shape
        c = c3 // 3
        qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        attn_area = self.window_size[0] * self.window_size[1]
        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            attn_area, attn_area, -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        x = (self.softmax(attn) @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        return x


class AttentiveLayer(nn.Module):
    """
    Standard MambaIRv2 Layer. Used for LL branch.
    Input resolution will be H/2 × W/2.
    """
    def __init__(self, dim, d_state, num_heads, window_size, shift_size, inner_rank,
                 num_tokens, convffn_kernel_size, mlp_ratio, qkv_bias=True, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.norm4 = norm_layer(dim)
        self.scale1 = nn.Parameter(1e-4 * torch.ones(dim), requires_grad=True)
        self.scale2 = nn.Parameter(1e-4 * torch.ones(dim), requires_grad=True)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.win_mhsa = WindowAttention(dim, (window_size, window_size), num_heads)
        self.assm = ASSM(self.dim, d_state, num_tokens=num_tokens, inner_rank=inner_rank, mlp_ratio=mlp_ratio)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn1 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, kernel_size=convffn_kernel_size, )
        self.convffn2 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, kernel_size=convffn_kernel_size, )
        self.embeddingA = nn.Embedding(inner_rank, d_state)
        nn.init.uniform_(self.embeddingA.weight, -1 / inner_rank, 1 / inner_rank)

    def forward(self, x, x_size, params, x_hf):
        h, w = x_size
        b, n, c = x.shape
        c3 = 3 * c
        shortcut = x
        x = self.norm1(x)
        qkv = self.wqkv(x)
        qkv = qkv.reshape(b, h, w, c3)
        if self.shift_size > 0:
            shifted_qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = params['attn_mask']
        else:
            shifted_qkv = qkv
            attn_mask = None
        x_windows = window_partition(shifted_qkv, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c3)
        attn_windows = self.win_mhsa(x_windows, rpi=params['rpi_sa'], mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        x_win = attn_x.view(b, n, c) + shortcut
        x_win = self.convffn1(self.norm2(x_win), x_size) + x_win
        x = shortcut * self.scale1 + x_win

        shortcut = x
        x_aca = self.assm(self.norm3(x), x_size, self.embeddingA, x_hf=x_hf) + x
        x = x_aca + self.convffn2(self.norm4(x_aca), x_size)
        x = shortcut * self.scale2 + x
        return x


class WaveletASSB(nn.Module):
    """
    W-ASSM Block: The core innovation of WaveMambaIR.
    Integrates DWT, Dual-Branch (Mamba LL + CNN HF), CFI, and IDWT.
    """
    def __init__(self, dim, d_state, num_heads, window_size, inner_rank, num_tokens,
                 convffn_kernel_size, mlp_ratio=4., qkv_bias=True, norm_layer=nn.LayerNorm, shift_size=0):
        super().__init__()

        # 1. DWT & IDWT
        self.dwt = DWT()
        self.idwt = IDWT()

        # 2. LL Branch: AttentiveLayer (Mamba + Window Attn)
        self.ll_branch = AttentiveLayer(
            dim=dim,
            d_state=d_state,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=shift_size,
            inner_rank=inner_rank,
            num_tokens=num_tokens,
            convffn_kernel_size=convffn_kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer
        )


        self.skff=SKFF(in_channels=dim, height=3, reduction=8)


        self.hf_dim = _high_frequency_width(dim)
        self.hf_compress = nn.Conv2d(dim, self.hf_dim, 1, 1, 0)

        # 3. HF Branch: DP-CNN
        self.hf_branch = HFBranch(in_channels=self.hf_dim, res_scale=0.1)

        # 4. Interaction: CFI
        self.cfi = CFI(ll_dim=dim, hf_dim=self.hf_dim)

        self.expand_conv = nn.Conv2d(self.hf_dim, 3 * dim, 1, 1, 0)
        nn.init.constant_(self.expand_conv.bias, 0)

    def forward(self, x, x_size, params_ll, return_freq=False):
        """
        x: (B, N, C) - Flattened input
        x_size: (H, W)
        params_ll: Dict containing masks/rpi for the Low-Resolution (H/2, W/2) branch
        """
        H, W = x_size
        B, N, C = x.shape
        x_img = x.transpose(1, 2).view(B, C, H, W)

        x_ll, x_hf = self.dwt(x_img)

        hf_subbands = torch.chunk(x_hf, 3, dim=1)
        x_hf_fused = self.skff(hf_subbands)

        x_hf_fused = self.hf_compress(x_hf_fused.contiguous())
        x_hf_out = self.hf_branch(x_hf_fused)

        x_ll_flat = x_ll.flatten(2).transpose(1, 2)
        ll_size = (H // 2, W // 2)
        x_ll_out_flat = self.ll_branch(x_ll_flat, ll_size, params_ll, x_hf_out)
        x_ll_out = x_ll_out_flat.transpose(1, 2).contiguous().view(B, C, H // 2, W // 2)

        x_hf_refined = self.cfi(x_ll_out, x_hf_out)

        x_final = self.expand_conv(x_hf_refined)
        x_rec = self.idwt(x_ll_out, x_final)

        x_out_flat = x_rec.flatten(2).transpose(1, 2)

        if return_freq:
            return x_out_flat, x_ll_out, x_final
        return x_out_flat


class WaveMambaIRBlockGroup(nn.Module):
    """
    Replaces BasicBlock. Stacks WaveletASSB.
    """
    def __init__(self,
                 dim,
                 d_state,
                 depth,
                 num_heads,
                 window_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.patch_unembed = PatchUnEmbed(dim)
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(
                WaveletASSB(
                    dim=dim,
                    d_state=d_state,
                    num_heads=num_heads,
                    window_size=window_size,
                    inner_rank=inner_rank,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    shift_size=0 if (i % 2 == 0) else window_size // 2
                )
            )

    def forward(self, x, x_size, params_ll, return_freq=False):
        shortcut = x
        x_ll, x_hf = None, None
        for i, layer in enumerate(self.layers):
            if return_freq and i == len(self.layers)-1:
                x, x_ll, x_hf = layer(x, x_size, params_ll, return_freq=True)
            else:
                x = layer(x, x_size, params_ll, return_freq=False)
        x = self.patch_unembed(x, x_size) # -> (B, C, H, W)
        x = self.conv(x)
        x = self.patch_embed(x)
        out = x + shortcut
        if return_freq:
            return out, x_ll, x_hf
        return out


class PatchEmbed(nn.Module):
    def __init__(self, norm=None):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])
        return x


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported.')
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch):
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class DWMamba(nn.Module):
    def __init__(self, scale=2, *, in_chans=3, embed_dim=48, d_state=8,
                 depths=(2, 2, 2, 2), num_heads=(4, 4, 4, 4), window_size=16,
                 inner_rank=32, num_tokens=64, convffn_kernel_size=5, mlp_ratio=2.0,
                 qkv_bias=True, patch_norm=True, upsampler="pixelshuffledirect",
                 resi_connection="1conv"):
        super().__init__()
        if len(depths) != len(num_heads) or not depths or min(depths) < 1:
            raise ValueError("DWMamba requires a positive depth and one head count per group.")
        if any(heads < 1 or embed_dim % heads for heads in num_heads):
            raise ValueError("Each DWMamba head count must divide embed_dim.")
        if min(embed_dim, d_state, inner_rank, num_tokens) < 1 or int(embed_dim * mlp_ratio) < 1:
            raise ValueError("DWMamba model, scan, and prompt dimensions must be positive.")
        if window_size < 1 or convffn_kernel_size < 1 or convffn_kernel_size % 2 == 0:
            raise ValueError("DWMamba requires a positive window size and a positive odd ConvFFN kernel size.")
        if scale < 1 or upsampler not in {"pixelshuffle", "pixelshuffledirect", "nearest+conv", "conv"}:
            raise ValueError("Invalid scale or upsampler for DWMamba.")
        if (upsampler == "nearest+conv" and scale != 4) or (upsampler == "conv" and scale != 1):
            raise ValueError("DWMamba nearest+conv requires scale 4 and conv requires scale 1.")
        if resi_connection not in {"1conv", "3conv"} or (resi_connection == "3conv" and embed_dim < 4):
            raise ValueError("DWMamba supports 1conv or 3conv residual connections (3conv requires embed_dim >= 4).")

        num_feat = 64
        mean = torch.tensor([0.4488, 0.4371, 0.4040] if in_chans == 3 else [0.0])
        self.register_buffer("mean", mean.view(1, -1, 1, 1), persistent=False)
        self.upscale = scale
        self.upsampler = upsampler
        self.window_size = window_size

        # 1. Shallow feature extraction
        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # 2. Deep feature extraction (WaveMamba Backbone)
        self.patch_embed = PatchEmbed(nn.LayerNorm(embed_dim) if patch_norm else None)
        self.patch_unembed = PatchUnEmbed(embed_dim)

        self.register_buffer('relative_position_index_SA', self.calculate_rpi_sa())

        self.layers = nn.ModuleList()
        for depth, heads in zip(depths, num_heads):
            layer = WaveMambaIRBlockGroup(
                dim=embed_dim,
                d_state=d_state,
                depth=depth,
                num_heads=heads,
                window_size=window_size,
                inner_rank=inner_rank,
                num_tokens=num_tokens,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
            )
            self.layers.append(layer)
        self.norm = nn.LayerNorm(embed_dim)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # 3. Reconstruction
        if self.upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(scale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, in_chans, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            self.upsample = UpsampleOneStep(scale, embed_dim, in_chans)
        elif self.upsampler == 'nearest+conv':
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, in_chans, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            self.conv_last = nn.Conv2d(embed_dim, in_chans, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def calculate_rpi_sa(self):
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        return relative_position_index

    def calculate_mask(self, x_size, device):
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1), device=device)
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, return_freq=False):
        # padding
        h_ori, w_ori = x.size()[-2], x.size()[-1]
        mod = self.window_size * 2  # Multiply by 2 because DWT downsizes by 2
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        # Repeat the upstream symmetric pattern when a side is smaller than half a window.
        if h_pad:
            x = x.index_select(2, _symmetric_indices(h_ori, h, x.device))
        if w_pad:
            x = x.index_select(3, _symmetric_indices(w_ori, w, x.device))

        mean = self.mean.to(dtype=x.dtype)
        x = image = x - mean
        ll_size = (h // 2, w // 2)
        attn_mask_ll = self.calculate_mask(ll_size, x.device)
        params_ll = {'attn_mask': attn_mask_ll, 'rpi_sa': self.relative_position_index_SA}

        # 1. Shallow
        x = self.conv_first(x)

        # 2. Body (WaveMamba)
        x_res = self.patch_embed(x)

        x_ll, x_hf = None, None
        for i, layer in enumerate(self.layers):
            if return_freq and i == len(self.layers)-1:
                x_res, x_ll, x_hf = layer(x_res, (h, w), params_ll, return_freq=True)
            else:
                x_res = layer(x_res, (h, w), params_ll, return_freq=False)

        x_res = self.norm(x_res)
        x_res = self.patch_unembed(x_res, (h, w))

        x = x + self.conv_after_body(x_res)

        # 3. Reconstruction
        if self.upsampler == 'pixelshuffle':
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
        elif self.upsampler == 'pixelshuffledirect':
            x = self.upsample(x)
        elif self.upsampler == 'nearest+conv':
            x = self.conv_before_upsample(x)
            x = self.lrelu(self.conv_up1(F.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(F.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(x)))
        else:
            x = image + self.conv_last(x)

        x = x + mean
        x = x[..., :h_ori * self.upscale, :w_ori * self.upscale]
        if return_freq:
            return x, x_ll, x_hf
        return x


@ARCH_REGISTRY.register()


def dwmamba(scale: int = 2, **kwargs):
    return DWMamba(scale=scale, **kwargs)
