"""FreDFT fusion modules: LFEM, NLFEM, FDFTM + cascade variants.

Ported from FreDFT-main (YOLOv5 dual-stream) for use in ultralytics YOLOMM.
Paper: Frequency Domain Feature Transform for Multi-Modal Object Detection.

Single-output modules (parallel fusion):
    LFEM  -> single fused tensor (B, C, H, W)
    NLFEM -> single fused tensor (B, C, H, W)
    FDFTM -> single fused tensor (B, C, H, W)

Dual-output modules (cascade fusion, faithful to paper):
    LFEM_D  -> [rgb', ir']  list of two tensors, each (B, C, H, W)
    NLFEM_D -> [rgb'', ir''] list of two tensors, each (B, C, H, W)
    FDFTM   -> single fused tensor (B, C, H, W)  (final merge)

Cascade pipeline: LFEM_D → NLFEM_D → FDFTM  (渐进式精炼，忠实于原论文)
"""

import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _to_3d(x):
    """(B, C, H, W) -> (B, H*W, C)"""
    B, C, H, W = x.shape
    return x.reshape(B, C, H * W).permute(0, 2, 1)


def _to_4d(x, h, w):
    """(B, H*W, C) -> (B, C, H, W)"""
    B, _, C = x.shape
    return x.permute(0, 2, 1).reshape(B, C, h, w)


def _channel_shuffle(x, groups):
    """Channel shuffle operation."""
    B, C, H, W = x.size()
    cpg = C // groups
    x = x.view(B, groups, cpg, H, W)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(B, -1, H, W)


# ---------------------------------------------------------------------------
# LayerNorm variants (for FDFTM)
# ---------------------------------------------------------------------------

class _BiasFreeLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class _WithBiasLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class _LayerNorm(nn.Module):
    def __init__(self, dim, bias=True):
        super().__init__()
        self.body = _WithBiasLayerNorm(dim) if bias else _BiasFreeLayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return _to_4d(self.body(_to_3d(x)), h, w)


# ---------------------------------------------------------------------------
# DeformConv2d (for LFEM)
# ---------------------------------------------------------------------------

class _DeformConv2d(nn.Module):
    """Modulated Deformable Convolution v2."""

    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)

        self.p_conv = nn.Conv2d(inc, 2 * kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_full_backward_hook(self._set_lr)

        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_full_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))

    def forward(self, x):
        input_dtype = x.dtype
        # Convolution layers run in model dtype (fp16 or fp32), but
        # offset arithmetic (meshgrid, gather, bilinear interp) must be fp32.
        offset = self.p_conv(x)
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))

        ks = self.kernel_size
        N = offset.size(1) // 2
        device = offset.device

        if self.padding:
            x = self.zero_padding(x)

        # Cast to fp32 for index arithmetic
        offset_fp32 = offset.float()
        x_fp32 = x.float()

        p = self._get_p(offset_fp32, device)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([
            torch.clamp(q_lt[..., :N], 0, x_fp32.size(2) - 1),
            torch.clamp(q_lt[..., N:], 0, x_fp32.size(3) - 1)
        ], dim=-1).long()
        q_rb = torch.cat([
            torch.clamp(q_rb[..., :N], 0, x_fp32.size(2) - 1),
            torch.clamp(q_rb[..., N:], 0, x_fp32.size(3) - 1)
        ], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        p = torch.cat([
            torch.clamp(p[..., :N], 0, x_fp32.size(2) - 1),
            torch.clamp(p[..., N:], 0, x_fp32.size(3) - 1)
        ], dim=-1)

        g_lt = (1 + (q_lt[..., :N].float() - p[..., :N])) * (1 + (q_lt[..., N:].float() - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].float() - p[..., :N])) * (1 - (q_rb[..., N:].float() - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].float() - p[..., :N])) * (1 - (q_lb[..., N:].float() - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].float() - p[..., :N])) * (1 + (q_rt[..., N:].float() - p[..., N:]))

        x_q_lt = self._get_x_q(x_fp32, q_lt, N)
        x_q_rb = self._get_x_q(x_fp32, q_rb, N)
        x_q_lb = self._get_x_q(x_fp32, q_lb, N)
        x_q_rt = self._get_x_q(x_fp32, q_rt, N)

        x_offset = (g_lt.unsqueeze(1) * x_q_lt + g_rb.unsqueeze(1) * x_q_rb +
                     g_lb.unsqueeze(1) * x_q_lb + g_rt.unsqueeze(1) * x_q_rt)

        if self.modulation:
            m = m.float().contiguous().permute(0, 2, 3, 1).unsqueeze(1)
            m = m.expand_as(x_offset)
            x_offset *= m

        x_offset = self._reshape_x_offset(x_offset, ks)
        # Cast back to model dtype for the final convolution
        out = self.conv(x_offset.to(input_dtype))
        return out

    def _get_p_n(self, N, device):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
            indexing='ij')
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        return p_n.view(1, 2 * N, 1, 1).float().to(device)

    def _get_p_0(self, h, w, N, device):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride),
            torch.arange(1, w * self.stride + 1, self.stride),
            indexing='ij')
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        return torch.cat([p_0_x, p_0_y], 1).float().to(device)

    def _get_p(self, offset, device):
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        p_n = self._get_p_n(N, device)
        p_0 = self._get_p_0(h, w, N, device)
        return p_0 + p_n + offset

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        max_idx = x.size(-1) - 1
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.clamp(0, max_idx)  # prevent out-of-bounds gather
        index = index.contiguous().unsqueeze(1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        return x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat(
            [x_offset[..., s:s + ks].contiguous().view(b, c, h, w * ks) for s in range(0, N, ks)], dim=-1)
        return x_offset.contiguous().view(b, c, h * ks, w * ks)


# ---------------------------------------------------------------------------
# CBS (Conv + BN + SiLU) helper
# ---------------------------------------------------------------------------

class _CBS(nn.Module):
    """Conv-BN-SiLU block."""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ===========================================================================
# LFEM - Local Feature Enhancement Module
# ===========================================================================

class LFEM(nn.Module):
    """Local Feature Enhancement Module (局部特征增强).

    对 RGB 和 IR 特征分别进行多尺度局部特征提取（1x1/3x3/空洞/可变形/深度卷积），
    各自残差连接后 Concat + Conv 融合为单个特征图。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.dfconv = _DeformConv2d(c, c, kernel_size=3, padding=1, bias=False, modulation=True)
        self.bn = nn.BatchNorm2d(c)
        self.silu = nn.SiLU()
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)
        # 融合层: Concat + Conv
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(2 * c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )

    def _enhance(self, fea):
        """Multi-scale local feature enhancement for one modality."""
        fea0 = self.CBSk1(fea)
        fea1 = self.CBSk3(fea0)
        fea2 = self.dconv(fea0)
        fea3 = self.silu(self.bn(self.dfconv(fea0)))
        fea4 = self.dwconv(fea0)
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + fea  # residual

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        new_rgb = self._enhance(rgb_fea)
        new_ir = self._enhance(ir_fea)
        return self.fuse_conv(torch.cat([new_rgb, new_ir], dim=1))


# ===========================================================================
# NLFEM - Non-Local / Cross-modal Global Modeling Module
# ===========================================================================

class NLFEM(nn.Module):
    """Non-Local Feature Enhancement / Cross-modal Global Modeling Module (跨模态全局注意力).

    通过 Key-Value 跨模态注意力和 GAP/GMP 全局池化进行跨模态交互，
    各自残差连接后 Concat + Conv 融合为单个特征图。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.conv = nn.Conv2d(c, c, kernel_size=1)
        self.key = _CBS(c, 1, 1, 1)
        self.value = _CBS(c, c, 1, 1)
        self.convb = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.conv_half = _CBS(2, 1, 1, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.layernorm = nn.LayerNorm([c, 1, 1])
        # 融合层: Concat + Conv
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(2 * c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        N, C, H, W = rgb_fea.shape
        rgb_conv = self.conv(rgb_fea)
        ir_conv = self.conv(ir_fea)

        # RGB receives info from IR
        rgb_avg = self.avg_pool(rgb_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_max = self.max_pool(rgb_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_key = self.key(rgb_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        rgb_value = self.value(rgb_fea).contiguous().view(N, 1, C, -1)

        ir_avg = self.avg_pool(ir_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_max = self.max_pool(ir_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_key = self.key(ir_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        ir_value = self.value(ir_fea).contiguous().view(N, 1, C, -1)

        # RGB enhanced by IR
        rgb_fea_ = torch.matmul(ir_value, rgb_key).contiguous().view(N, C, 1, 1)
        rgb_fea_avg = torch.matmul(rgb_avg, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_max = torch.matmul(rgb_max, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_cat = torch.cat([rgb_fea_avg, rgb_fea_max], 1)
        out_rgb = self.layernorm(self.convb(rgb_fea_)).sigmoid() * self.conv_half(rgb_fea_cat) + rgb_fea

        # IR enhanced by RGB
        ir_fea_ = torch.matmul(rgb_value, ir_key).contiguous().view(N, C, 1, 1)
        ir_fea_avg = torch.matmul(ir_avg, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_max = torch.matmul(ir_max, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_cat = torch.cat([ir_fea_avg, ir_fea_max], 1)
        out_ir = self.layernorm(self.convb(ir_fea_)).sigmoid() * self.conv_half(ir_fea_cat) + ir_fea

        return self.fuse_conv(torch.cat([out_rgb, out_ir], dim=1))


# ===========================================================================
# FDCA - Frequency Domain Cross-modal Attention (FDFTM 子模块)
# ===========================================================================

class _FDCA(nn.Module):
    """Frequency Domain Cross-modal Attention."""

    def __init__(self, dim, bias=False):
        super().__init__()
        self.norm1 = _LayerNorm(dim, bias=True)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(dim * 2, bias=True)

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        rgb_fea_norm = self.norm1(rgb_fea)
        ir_fea_norm = self.norm1(ir_fea)

        rgb_hidden = self.to_hidden(rgb_fea_norm)
        ir_hidden = self.to_hidden(ir_fea_norm)

        rgb_q, rgb_k, rgb_v = self.to_hidden_dw(rgb_hidden).chunk(3, dim=1)
        ir_q, ir_k, ir_v = self.to_hidden_dw(ir_hidden).chunk(3, dim=1)

        input_dtype = rgb_q.dtype

        rgb_q_fft = torch.fft.rfft2(rgb_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())
        ir_q_fft = torch.fft.rfft2(ir_q.float())
        ir_k_fft = torch.fft.rfft2(ir_k.float())

        rgb_out = torch.fft.irfft2(rgb_q_fft * rgb_k_fft, s=(rgb_q.shape[2], rgb_q.shape[3])).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_q_fft * ir_k_fft, s=(ir_q.shape[2], ir_q.shape[3])).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        rgb_output = self.project_out(ir_v * rgb_out)
        ir_output = self.project_out(rgb_v * ir_out)
        return rgb_output, ir_output


# ===========================================================================
# FDFFN - Frequency Domain Feed-Forward Network (FDFTM 子模块)
# ===========================================================================

class _FDFFN(nn.Module):
    """Frequency Domain Feed-Forward Network."""

    def __init__(self, dim, ffn_expansion_factor=3, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)

        self.dwconv3x3 = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=bias)
        self.dwconv5x5 = nn.Conv2d(hidden, hidden, 5, 1, 2, groups=hidden, bias=bias)
        self.dwconv7x7 = nn.Conv2d(hidden, hidden, 7, 1, 3, groups=hidden, bias=bias)
        self.relu3 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.relu7 = nn.ReLU()

        self.dwconv3x3_1 = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=bias)
        self.dwconv5x5_1 = nn.Conv2d(hidden, hidden, 5, 1, 2, groups=hidden, bias=bias)
        self.dwconv7x7_1 = nn.Conv2d(hidden, hidden, 7, 1, 3, groups=hidden, bias=bias)
        self.relu3_1 = nn.ReLU()
        self.relu5_1 = nn.ReLU()
        self.relu7_1 = nn.ReLU()

        self.project_out = nn.Conv2d(hidden * 3, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x3 = self.relu3(self.dwconv3x3(x))
        x5 = self.relu5(self.dwconv5x5(x))
        x7 = self.relu7(self.dwconv7x7(x))

        input_dtype = x3.dtype
        x3_fft = torch.fft.rfft2(x3.float())
        x5_fft = torch.fft.rfft2(x5.float())
        x7_fft = torch.fft.rfft2(x7.float())

        x1_3, x2_3, x3_3 = x3_fft.chunk(3, dim=1)
        x1_5, x2_5, x3_5 = x5_fft.chunk(3, dim=1)
        x1_7, x2_7, x3_7 = x7_fft.chunk(3, dim=1)

        x3_fft = torch.cat([x1_3, x1_5, x1_7], dim=1)
        x5_fft = torch.cat([x2_3, x2_5, x2_7], dim=1)
        x7_fft = torch.cat([x3_3, x3_5, x3_7], dim=1)

        x3 = torch.fft.irfft2(x3_fft, s=(x3.shape[2], x3.shape[3])).to(input_dtype)
        x5 = torch.fft.irfft2(x5_fft, s=(x5.shape[2], x5.shape[3])).to(input_dtype)
        x7 = torch.fft.irfft2(x7_fft, s=(x7.shape[2], x7.shape[3])).to(input_dtype)

        x3 = self.relu3_1(self.dwconv3x3_1(x3))
        x5 = self.relu5_1(self.dwconv5x5_1(x5))
        x7 = self.relu7_1(self.dwconv7x7_1(x7))

        return self.project_out(torch.cat([x3, x5, x7], dim=1))


# ===========================================================================
# FDFTM - Frequency Domain Feature Transform Module
# ===========================================================================

class FDFTM(nn.Module):
    """Frequency Domain Feature Transform Module (频域特征变换融合).

    先通过频域跨模态注意力(FDCA)增强，再经频域前馈(FDFFN)处理，
    最后 Concat + Conv 融合两个模态为单个特征图。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn = _FDCA(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# PADCF - Phase-Amplitude Disentangled Cross-Modal Fusion (幅度-相位解耦)
# ===========================================================================

class _PADCF(nn.Module):
    """Phase-Amplitude Disentangled Cross-Modal Fusion (幅度-相位解耦跨模态融合).

    解决现有频域融合方法的根本缺陷: 复数乘法 Q·K = |Q|·|K|·e^{j(θ_Q+θ_K)}
    将幅度(语义信息)和相位(空间结构)纠缠处理, 而这两者需要完全不同的融合策略.

    核心创新: 显式解耦频谱的幅度和相位, 分别施加差异化的跨模态融合规则:
      幅度融合 — 跨模态能量互补 (IR 补充 RGB 遗漏的频率能量, 反之亦然)
      相位融合 — 保留主模态空间结构, 辅助模态补充 (圆周插值, 处理相位回绕)

    数学公式:
      X_rgb = |X_rgb|·e^{jθ_rgb},  X_ir = |X_ir|·e^{jθ_ir}

      幅度: amp_for_rgb = w·|X_ir| + (1-w)·|X_rgb|     (IR → RGB 能量互补)
            amp_for_ir  = w·|X_rgb| + (1-w)·|X_ir|     (RGB → IR 能量互补)

      相位: phase_for_rgb = CircInterp(θ_rgb, θ_ir, α)  (主要保留 RGB 空间结构)
            phase_for_ir  = CircInterp(θ_ir, θ_rgb, α)  (主要保留 IR 空间结构)

      其中 w, α 由两个模态的全局频谱统计自适应生成 (逐通道).

    理论依据: Oppenheim & Lim (1981) 证明相位谱决定空间结构, 幅度谱决定特征能量.
              RGB 空间精度高(相位应主导), IR 热辐射稳定(幅度应互补).
    """

    def __init__(self, dim, bias=False):
        super().__init__()
        hidden = dim * 2
        self.norm1 = _LayerNorm(dim, bias=True)

        # 特征投影 (用于频域分析)
        self.to_feat = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)
        self.to_feat_dw = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1,
                                    groups=hidden, bias=bias)

        # Value 投影 (用于跨模态门控, 与 FDCA 角色相同)
        self.to_v = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)
        self.to_v_dw = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1,
                                 groups=hidden, bias=bias)

        # 幅度融合权重生成器
        # 输入: 双模态全局幅度统计 (2*hidden)  输出: 逐通道融合权重 (hidden)
        mid = max(hidden // 4, 8)
        self.amp_gate = nn.Sequential(
            nn.Linear(hidden * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, hidden, bias=False),
        )

        # 相位融合权重生成器
        # 输入: 双模态全局幅度统计 (2*hidden)  输出: 逐通道相位保留权重 (hidden)
        self.phase_gate = nn.Sequential(
            nn.Linear(hidden * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, hidden, bias=False),
        )

        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(hidden, bias=True)

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]

        rgb_norm = self.norm1(rgb_fea)
        ir_norm = self.norm1(ir_fea)

        # 特征投影 + Value 投影
        rgb_feat = self.to_feat_dw(self.to_feat(rgb_norm))
        ir_feat = self.to_feat_dw(self.to_feat(ir_norm))
        rgb_v = self.to_v_dw(self.to_v(rgb_norm))
        ir_v = self.to_v_dw(self.to_v(ir_norm))

        input_dtype = rgb_feat.dtype
        H, W = rgb_feat.shape[2], rgb_feat.shape[3]

        # ========== 频域变换 ==========
        rgb_fft = torch.fft.rfft2(rgb_feat.float())
        ir_fft = torch.fft.rfft2(ir_feat.float())

        # ========== 幅度-相位解耦 ==========
        rgb_amp = rgb_fft.abs()
        rgb_phase = rgb_fft.angle()
        ir_amp = ir_fft.abs()
        ir_phase = ir_fft.angle()

        # ========== 内容自适应融合权重生成 ==========
        B, C = rgb_amp.shape[:2]
        # 全局幅度统计作为上下文信号
        rgb_amp_stat = rgb_amp.mean(dim=(-2, -1))    # (B, C)
        ir_amp_stat = ir_amp.mean(dim=(-2, -1))      # (B, C)
        amp_ctx = torch.cat([rgb_amp_stat, ir_amp_stat], dim=1)  # (B, 2C)

        w = self.amp_gate(amp_ctx).view(B, C, 1, 1).sigmoid()       # 幅度互补权重
        alpha = self.phase_gate(amp_ctx).view(B, C, 1, 1).sigmoid() # 相位保留权重

        # ========== 差异化幅度融合 (跨模态能量互补) ==========
        # RGB 方向: IR 幅度补充 RGB 的频率能量
        rgb_fused_amp = w * ir_amp + (1.0 - w) * rgb_amp
        # IR 方向: RGB 幅度补充 IR 的频率能量
        ir_fused_amp = w * rgb_amp + (1.0 - w) * ir_amp

        # ========== 差异化相位融合 (圆周插值, 处理 2π 回绕) ==========
        # RGB 方向: 主要保留 RGB 空间结构, IR 补充
        rgb_fused_phase = torch.atan2(
            alpha * torch.sin(rgb_phase) + (1.0 - alpha) * torch.sin(ir_phase),
            alpha * torch.cos(rgb_phase) + (1.0 - alpha) * torch.cos(ir_phase),
        )
        # IR 方向: 主要保留 IR 空间结构, RGB 补充
        ir_fused_phase = torch.atan2(
            alpha * torch.sin(ir_phase) + (1.0 - alpha) * torch.sin(rgb_phase),
            alpha * torch.cos(ir_phase) + (1.0 - alpha) * torch.cos(rgb_phase),
        )

        # ========== 重组融合频谱 ==========
        rgb_fused_fft = rgb_fused_amp * torch.exp(1j * rgb_fused_phase)
        ir_fused_fft = ir_fused_amp * torch.exp(1j * ir_fused_phase)

        # ========== 逆变换回空间域 ==========
        rgb_out = torch.fft.irfft2(rgb_fused_fft, s=(H, W)).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_fused_fft, s=(H, W)).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        # ========== 跨模态 Value 门控 (保留自 FDCA 的设计) ==========
        rgb_output = self.project_out(ir_v * rgb_out)
        ir_output = self.project_out(rgb_v * ir_out)
        return rgb_output, ir_output


# ===========================================================================
# _PADCF_V2 - Cross-Spectral Conditioned Phase-Amplitude Disentangled Fusion
# ===========================================================================

class _PADCF_V2(nn.Module):
    """Cross-Spectral Conditioned Phase-Amplitude Disentangled Fusion.

    在 _PADCF 基础上增加互功率谱条件:
      - _PADCF: 仅用单模态幅度统计 GAP(|X_rgb|), GAP(|X_ir|) 生成融合权重
      - _PADCF_V2: 增加 S = X_rgb * X_ir.conj() 的统计作为条件
        - |S| 捕获跨模态幅度相关性
        - cos(angle(S)) 捕获相位相干性
      - amp_gate = MLP(rgb_stat, ir_stat, cross_amp_stat)
      - phase_gate = MLP(rgb_stat, ir_stat, phase_coherence_stat)
    """

    def __init__(self, dim, bias=False):
        super().__init__()
        hidden = dim * 2
        self.norm1 = _LayerNorm(dim, bias=True)
        self.to_feat = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)
        self.to_feat_dw = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1,
                                     groups=hidden, bias=bias)
        self.to_v = nn.Conv2d(dim, hidden, kernel_size=1, bias=bias)
        self.to_v_dw = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1,
                                 groups=hidden, bias=bias)

        mid = max(hidden // 4, 8)
        self.amp_gate = nn.Sequential(
            nn.Linear(hidden * 3, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, hidden, bias=False),
        )
        self.phase_gate = nn.Sequential(
            nn.Linear(hidden * 3, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, hidden, bias=False),
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(hidden, bias=True)

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        rgb_norm = self.norm1(rgb_fea)
        ir_norm = self.norm1(ir_fea)

        rgb_feat = self.to_feat_dw(self.to_feat(rgb_norm))
        ir_feat = self.to_feat_dw(self.to_feat(ir_norm))
        rgb_v = self.to_v_dw(self.to_v(rgb_norm))
        ir_v = self.to_v_dw(self.to_v(ir_norm))

        input_dtype = rgb_feat.dtype
        H, W = rgb_feat.shape[2], rgb_feat.shape[3]

        rgb_fft = torch.fft.rfft2(rgb_feat.float())
        ir_fft = torch.fft.rfft2(ir_feat.float())

        rgb_amp = rgb_fft.abs()
        rgb_phase = rgb_fft.angle()
        ir_amp = ir_fft.abs()
        ir_phase = ir_fft.angle()

        cross_spec = rgb_fft * ir_fft.conj()
        cross_amp = cross_spec.abs()
        phase_coherence = torch.cos(cross_spec.angle())

        B, C = rgb_amp.shape[:2]
        rgb_amp_stat = rgb_amp.mean(dim=(-2, -1))
        ir_amp_stat = ir_amp.mean(dim=(-2, -1))
        cross_amp_stat = cross_amp.mean(dim=(-2, -1))
        phase_coherence_stat = phase_coherence.mean(dim=(-2, -1))

        amp_ctx = torch.cat([rgb_amp_stat, ir_amp_stat, cross_amp_stat], dim=1)
        phase_ctx = torch.cat([rgb_amp_stat, ir_amp_stat, phase_coherence_stat], dim=1)

        w = self.amp_gate(amp_ctx).view(B, C, 1, 1).sigmoid()
        alpha = self.phase_gate(phase_ctx).view(B, C, 1, 1).sigmoid()

        rgb_fused_amp = w * ir_amp + (1.0 - w) * rgb_amp
        ir_fused_amp = w * rgb_amp + (1.0 - w) * ir_amp

        rgb_fused_phase = torch.atan2(
            alpha * torch.sin(rgb_phase) + (1.0 - alpha) * torch.sin(ir_phase),
            alpha * torch.cos(rgb_phase) + (1.0 - alpha) * torch.cos(ir_phase),
        )
        ir_fused_phase = torch.atan2(
            alpha * torch.sin(ir_phase) + (1.0 - alpha) * torch.sin(rgb_phase),
            alpha * torch.cos(ir_phase) + (1.0 - alpha) * torch.cos(rgb_phase),
        )

        rgb_fused_fft = rgb_fused_amp * torch.exp(1j * rgb_fused_phase)
        ir_fused_fft = ir_fused_amp * torch.exp(1j * ir_fused_phase)

        rgb_out = torch.fft.irfft2(rgb_fused_fft, s=(H, W)).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_fused_fft, s=(H, W)).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        rgb_output = self.project_out(ir_v * rgb_out)
        ir_output = self.project_out(rgb_v * ir_out)
        return rgb_output, ir_output


# ===========================================================================
# FDFTM_V3 - Phase-Amplitude Disentangled Frequency Domain Feature Transform
# ===========================================================================

class FDFTM_V3(nn.Module):
    """Frequency Domain Feature Transform Module V3 (幅度-相位解耦版).

    使用 PADCF (Phase-Amplitude Disentangled Cross-Modal Fusion) 替换原版 FDCA,
    显式解耦频域幅度和相位进行差异化跨模态融合, 解决复数乘法的纠缠问题.
    其余结构 (FDFFN, 残差连接, 最终融合) 与 FDFTM 保持一致.

    与 FDFTM 的区别:
      FDFTM:    _FDCA  (Q·K 复数乘法 → 幅度-相位纠缠)
      FDFTM_V3: _PADCF (幅度-相位解耦 → 差异化融合 + 圆周相位插值)

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn = _PADCF(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# FDFTM_V4 - Cross-Spectral Conditioned Phase-Amplitude Disentangled FDFTM
# ===========================================================================

class FDFTM_V4(nn.Module):
    """Frequency Domain Feature Transform Module V4 (互功率谱条件化幅度-相位解耦版).

    使用 _PADCF_V2 替换 _PADCF, 将融合权重从单模态统计扩展为互功率谱条件化,
    使幅度/相位门控具有真正的跨模态感知能力.

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn = _PADCF_V2(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# CMSG - Cross-Modal Spectral Gating (跨模态频域门控)
# ===========================================================================

class _CMSG(nn.Module):
    """Cross-Modal Spectral Gating (跨模态频域门控).

    利用辅助模态 (auxiliary) 的频谱幅度来指导主模态 (primary) 的频域滤波,
    实现跨模态频率引导的自适应特征增强.

    核心原理:
      X_p = FFT(primary),  X_a = FFT(auxiliary)
      ratio = |X_a| / (|X_p| + ε)        — 跨模态频率能量比值
      gate  = σ(τ · ratio + bias)         — 自适应频域门控
      X_p'  = X_p · gate                  — 频域滤波
      out   = iFFT(X_p')                  — 返回空间域

    门控语义:
      - IR 和 RGB 在某频率处都强 → ratio ≈ 1 → 保留 (跨模态一致，真实目标)
      - IR 强但 RGB 弱          → ratio > 1 → 增强 (IR 发现了 RGB 遗漏的结构)
      - RGB 强但 IR 弱          → ratio < 1 → 抑制 (可能是纹理噪声)

    Parameters:
        dim: 输入通道数
        reduction: SE路径通道压缩比 (用于生成内容自适应的 τ 和 bias)
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(dim // reduction, 8)

        # 内容自适应参数生成器 (轻量 SE 路径)
        # 从 primary 特征的全局统计中生成逐通道的 τ (温度) 和 bias
        self.gate_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),  # dim for τ, dim for bias
        )

        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()

    def forward(self, primary, auxiliary):
        """
        Args:
            primary:   主模态特征 (B, C, H, W) — 被增强的模态
            auxiliary: 辅助模态特征 (B, C, H, W) — 提供频率引导的模态
        Returns:
            enhanced primary feature (B, C, H, W)
        """
        B, C, H, W = primary.shape
        dtype = primary.dtype

        # 1. 生成内容自适应的门控参数
        params = self.gate_gen(primary).view(B, 2, C, 1, 1).float()
        tau  = params[:, 0]   # 温度系数 (控制门控灵敏度)
        bias = params[:, 1]   # 偏置 (控制门控基准线)

        # 2. 双模态频域变换
        p_fft = torch.fft.rfft2(primary.float())    # 主模态频谱
        a_fft = torch.fft.rfft2(auxiliary.float())   # 辅助模态频谱

        # 3. 跨模态频率能量比值 (核心创新)
        p_amp = p_fft.abs()    # |X_primary|
        a_amp = a_fft.abs()    # |X_auxiliary|
        ratio = a_amp / (p_amp + 1e-8)  # 跨模态频率能量比

        # 4. 自适应频域门控
        gate = torch.sigmoid(tau * ratio + bias)

        # 5. 频域滤波 + 逆变换
        p_fft_gated = p_fft * gate
        out = torch.fft.irfft2(p_fft_gated, s=(H, W)).to(dtype)

        return self.act(self.norm(out))


# ===========================================================================
# _CMSG_V2 - Phase-Coherence Weighted Cross-Modal Spectral Gating
# ===========================================================================

class _CMSG_V2(nn.Module):
    """Phase-Coherence Weighted Cross-Modal Spectral Gating (相位相干加权的跨模态频域门控).

    在 _CMSG 基础上增加相位相干性调制:
      - _CMSG: 仅用幅度比 |auxiliary|/|primary| 门控, 忽略两模态的空间对齐
      - _CMSG_V2: 增加 phase_coherence = cos(θ_primary - θ_auxiliary) 作为调制因子
        - 高相干(相位一致) -> 门控更强 -> 跨模态滤波更积极
        - 低相干(相位差异) -> 门控减弱 -> 保守滤波避免噪声放大

    理论依据: 相位相干性是信号处理中衡量两信号相关性的标准度量.
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(dim // reduction, 8)
        self.gate_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),
        )
        # 相位相干调制: 从相位相干统计生成平滑调制权重
        self.coherence_mod = nn.Sequential(
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim, bias=False),
        )
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()

    def forward(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        params = self.gate_gen(primary).view(B, 2, C, 1, 1).float()
        tau = params[:, 0]
        bias = params[:, 1]

        p_fft = torch.fft.rfft2(primary.float())
        a_fft = torch.fft.rfft2(auxiliary.float())

        p_amp = p_fft.abs()
        a_amp = a_fft.abs()
        ratio = a_amp / (p_amp + 1e-8)
        gate = torch.sigmoid(tau * ratio + bias)

        # 相位相干性: cos(θ_p - θ_a), 范围 [-1, 1], 高值表示对齐
        p_phase = p_fft.angle()
        a_phase = a_fft.angle()
        phase_diff = p_phase - a_phase
        coherence = torch.cos(phase_diff)  # (B, C, H, W//2+1)
        coherence_stat = coherence.mean(dim=(-2, -1))  # (B, C)
        coherence_weight = self.coherence_mod(coherence_stat).view(B, C, 1, 1).sigmoid()

        gate = gate * coherence_weight

        p_fft_gated = p_fft * gate
        out = torch.fft.irfft2(p_fft_gated, s=(H, W)).to(dtype)
        return self.act(self.norm(out))


# ===========================================================================
# LFEM_D_V2 - Local Feature Enhancement Module V2 (CMSG 替代 DCN)
# ===========================================================================

class LFEM_D_V2(nn.Module):
    """LFEM with Cross-Modal Spectral Gating, dual-stream output.

    与 LFEM_D 的区别:
      LFEM_D:    四分支中使用 _DeformConv2d (手写可变形卷积, 慢且吃显存)
      LFEM_D_V2: 四分支中使用 _CMSG (跨模态频域门控, 快速且与频域融合框架一致)

    关键改进:
      1. 用 CMSG 替代 DCN, 利用辅助模态频谱指导主模态的频域自适应滤波
      2. _enhance() 接收双模态输入, 实现真正的跨模态局部特征增强
      3. 与下游 FDCA/FDFFN 保持频域操作一致性

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea', ir_fea']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        # 核心改进: 用 CMSG 替代 _DeformConv2d
        self.cmsg = _CMSG(c)
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)

    def _enhance(self, primary, auxiliary):
        """Cross-modal local feature enhancement.

        Args:
            primary:   主模态特征 (被增强)
            auxiliary: 辅助模态特征 (提供频率引导)
        """
        fea0 = self.CBSk1(primary)
        fea1 = self.CBSk3(fea0)                       # 3×3 标准卷积
        fea2 = self.dconv(fea0)                        # 3×3 空洞卷积 (d=3)
        fea3 = self.cmsg(fea0, auxiliary)              # CMSG 跨模态频域门控
        fea4 = self.dwconv(fea0)                       # 3×3 深度卷积
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + primary           # 残差连接

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        # RGB 用 IR 引导增强, IR 用 RGB 引导增强
        return [self._enhance(rgb_fea, ir_fea), self._enhance(ir_fea, rgb_fea)]


# ===========================================================================
# LFEM_D_V3 - Local Feature Enhancement Module V3 (_CMSG_V2 相位相干版)
# ===========================================================================

class LFEM_D_V3(nn.Module):
    """LFEM with Phase-Coherence Weighted CMSG (_CMSG_V2), dual-stream output.

    与 LFEM_D_V2 的区别: 使用 _CMSG_V2 替代 _CMSG, 引入相位相干性调制,
    使跨模态频域门控在相位对齐时更积极, 相位差异时更保守.

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea', ir_fea']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.cmsg = _CMSG_V2(c)
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)

    def _enhance(self, primary, auxiliary):
        fea0 = self.CBSk1(primary)
        fea1 = self.CBSk3(fea0)
        fea2 = self.dconv(fea0)
        fea3 = self.cmsg(fea0, auxiliary)
        fea4 = self.dwconv(fea0)
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + primary

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        return [self._enhance(rgb_fea, ir_fea), self._enhance(ir_fea, rgb_fea)]


# ===========================================================================
# LFEM_D - Local Feature Enhancement Module (Dual-output, for cascade)
# ===========================================================================

# ===========================================================================
# CMFCA - Cross-Modal Frequency Cross-Attention (改进版 FDCA)
# ===========================================================================

class _CMFCA(nn.Module):
    """Cross-Modal Frequency Cross-Attention (跨模态频域交叉注意力).

    与原版 _FDCA 的核心区别:
      _FDCA:  rgb_q * rgb_k (自注意力) → 再用 ir_v 门控
      _CMFCA: rgb_q * ir_k  (交叉注意力) → 频域中直接建模跨模态相关性
    同时引入可学习频率掩码, 自适应选择有用的频率成分。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: (rgb_output, ir_output)  each (B, C, H, W)
    """

    def __init__(self, dim, bias=False):
        super().__init__()
        self.norm1 = _LayerNorm(dim, bias=True)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(
            dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias,
        )
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(dim * 2, bias=True)

        # 可学习频率掩码: 逐通道自适应频率选择
        # shape = (1, dim*2, 1, 1), 在频域广播到 (B, C, H, W//2+1)
        self.freq_mask_rgb = nn.Parameter(torch.ones(1, dim * 2, 1, 1))
        self.freq_mask_ir = nn.Parameter(torch.ones(1, dim * 2, 1, 1))

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        rgb_fea_norm = self.norm1(rgb_fea)
        ir_fea_norm = self.norm1(ir_fea)

        rgb_hidden = self.to_hidden(rgb_fea_norm)
        ir_hidden = self.to_hidden(ir_fea_norm)

        rgb_q, rgb_k, rgb_v = self.to_hidden_dw(rgb_hidden).chunk(3, dim=1)
        ir_q, ir_k, ir_v = self.to_hidden_dw(ir_hidden).chunk(3, dim=1)

        input_dtype = rgb_q.dtype

        # 核心改进1: 跨模态频域交叉注意力
        # 原版: rgb_q_fft * rgb_k_fft (自注意力)
        # 改进: rgb_q_fft * ir_k_fft  (交叉注意力 — RGB query 在频域中查询 IR key)
        rgb_q_fft = torch.fft.rfft2(rgb_q.float())
        ir_k_fft = torch.fft.rfft2(ir_k.float())
        ir_q_fft = torch.fft.rfft2(ir_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())

        # 核心改进2: 可学习频率掩码, 自适应过滤无用频率成分
        rgb_cross = rgb_q_fft * ir_k_fft * self.freq_mask_rgb  # RGB←IR 跨模态
        ir_cross = ir_q_fft * rgb_k_fft * self.freq_mask_ir    # IR←RGB 跨模态

        rgb_out = torch.fft.irfft2(rgb_cross, s=(rgb_q.shape[2], rgb_q.shape[3])).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_cross, s=(ir_q.shape[2], ir_q.shape[3])).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        rgb_output = self.project_out(ir_v * rgb_out)
        ir_output = self.project_out(rgb_v * ir_out)
        return rgb_output, ir_output


# ===========================================================================
# FDFTM_V2 - Frequency Domain Feature Transform Module V2
# ===========================================================================

class FDFTM_V2(nn.Module):
    """Frequency Domain Feature Transform Module V2 (频域特征变换融合 V2).

    使用 CMFCA (Cross-Modal Frequency Cross-Attention) 替换原版 FDCA,
    实现真正的跨模态频域交叉注意力, 并引入可学习频率掩码。
    其余结构 (FDFFN, 残差连接, 最终融合) 与 FDFTM 保持一致。

    与 FDFTM 的区别:
      FDFTM:    _FDCA  (自注意力 + V门控)
      FDFTM_V2: _CMFCA (跨模态交叉注意力 + 可学习频率掩码)

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn = _CMFCA(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# LFEM_D - Local Feature Enhancement Module (Dual-output, for cascade)
# ===========================================================================

class LFEM_D(nn.Module):
    """LFEM with dual-stream output for cascade pipeline (忠实于原论文).

    对 RGB 和 IR 特征分别进行多尺度局部特征增强，各自残差连接，
    保持双流输出供下游 NLFEM_D 继续处理。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea', ir_fea']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.dfconv = _DeformConv2d(c, c, kernel_size=3, padding=1, bias=False, modulation=True)
        self.bn = nn.BatchNorm2d(c)
        self.silu = nn.SiLU()
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)

    def _enhance(self, fea):
        """Multi-scale local feature enhancement for one modality."""
        fea0 = self.CBSk1(fea)
        fea1 = self.CBSk3(fea0)
        fea2 = self.dconv(fea0)
        fea3 = self.silu(self.bn(self.dfconv(fea0)))
        fea4 = self.dwconv(fea0)
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + fea  # residual

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        return [self._enhance(rgb_fea), self._enhance(ir_fea)]


# ===========================================================================
# NLFEM_D_V2 - Spectral Cross-Correlation Non-Local Enhancement (频域版)
# ===========================================================================

class NLFEM_D_V2(nn.Module):
    """Spectral Cross-Correlation Non-Local Enhancement (频域互相关非局部增强).

    解决原版 NLFEM_D 的根本缺陷:
      原版 NLFEM_D 用 AdaptiveAvgPool (=频域只保留 DC 分量) + rank-1 matmul,
      丢弃了所有非零频率信息, 在频域级联流水线中造成域断裂.

    核心创新: 用跨模态频谱互相关 (Cross-Spectral Correlation) 替代空间域 GAP+matmul,
    在频域中直接计算两个模态在每个频率 (u,v) 处的全局相关性.

    数学原理:
      S_xy(u,v) = X_rgb(u,v) · X_ir*(u,v)     — 跨谱相关 (互功率谱)
      其中 X* 是复共轭. S_xy 在每个频率点保留了完整的跨模态关系:
        |S_xy| = |X_rgb|·|X_ir|               — 两模态的联合频率能量
        ∠S_xy = θ_rgb - θ_ir                  — 两模态的相位差 (空间对齐度)

      通道注意力: w_c = σ(MLP(GAP(|S_xy|)))   — 从联合频率能量生成通道权重
      空间调制:   m   = iFFT(S_xy · w_c)       — 频域加权后的空间调制图

    与原版 NLFEM_D 的区别:
      NLFEM_D:    GAP(全频率→DC标量) + rank-1 matmul → 空间域, 丢频率信息
      NLFEM_D_V2: 跨谱互相关(保留全频率) + 频域通道注意力 → 频域, 保留频率信息

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea'', ir_fea'']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        mid = max(c // 4, 8)

        # 特征投影 (1×1 conv → 3×3 DW conv, 轻量特征提取)
        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.proj_dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False)

        # 跨谱通道注意力: 从联合频率能量中提取通道级重要性
        # 输入: 两个模态的全局频谱能量统计 (2C)
        # 输出: 逐通道注意力权重 (C)
        self.channel_attn = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )

        # 空间调制投影: 将频域互相关结果映射为空间调制信号
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.Sigmoid(),
        )

    def _cross_spectral_enhance(self, primary, auxiliary):
        """用辅助模态的频谱互相关来增强主模态.

        Args:
            primary:   主模态 (被增强)
            auxiliary: 辅助模态 (提供全局频率引导)
        Returns:
            增强后的主模态特征
        """
        B, C, H, W = primary.shape
        dtype = primary.dtype

        # 1. 特征投影
        p = self.proj_dw(self.proj(primary))
        a = self.proj_dw(self.proj(auxiliary))

        # 2. 频域变换
        p_fft = torch.fft.rfft2(p.float())    # (B, C, H, W//2+1) complex
        a_fft = torch.fft.rfft2(a.float())    # (B, C, H, W//2+1) complex

        # 3. 跨谱互相关 (Cross-Spectral Correlation)
        # S_xy = X_primary · X_auxiliary*  (互功率谱)
        # |S_xy| = 联合频率能量, ∠S_xy = 相位差 (空间对齐度)
        cross_spec = p_fft * a_fft.conj()  # (B, C, H, W//2+1) complex

        # 4. 从互功率谱的全局能量统计生成通道注意力
        cross_amp = cross_spec.abs()  # 联合频率能量 (B, C, H, W//2+1)
        p_amp = p_fft.abs()
        # 全局频谱能量统计
        cross_stat = cross_amp.mean(dim=(-2, -1))  # (B, C)
        p_stat = p_amp.mean(dim=(-2, -1))           # (B, C)
        attn_input = torch.cat([cross_stat, p_stat], dim=1)  # (B, 2C)
        w_c = self.channel_attn(attn_input).view(B, C, 1, 1).sigmoid()  # (B, C, 1, 1)

        # 5. 频域加权: 用通道注意力调制互相关频谱
        cross_spec_weighted = cross_spec * w_c

        # 6. 逆变换: 得到空间域调制图
        spatial_mod = torch.fft.irfft2(cross_spec_weighted, s=(H, W)).to(dtype)

        # 7. 空间调制: 用互相关调制信号增强主模态
        gate = self.spatial_proj(spatial_mod)
        return primary * gate + primary  # 残差连接

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        # RGB 用 IR 的频谱互相关引导, IR 用 RGB 的频谱互相关引导
        out_rgb = self._cross_spectral_enhance(rgb_fea, ir_fea)
        out_ir = self._cross_spectral_enhance(ir_fea, rgb_fea)
        return [out_rgb, out_ir]


# ===========================================================================
# NLFEM_D_V3 - Dual-Domain Cross-Spectral Enhancement with Phase Spatial Attention
# ===========================================================================

class NLFEM_D_V3(nn.Module):
    """Dual-Domain Cross-Spectral Enhancement with Phase Spatial Attention.

    在 NLFEM_D_V2 基础上增加相位空间注意力:
      - NLFEM_D_V2: 仅用 |S_xy| 的通道注意力 + 互相关空间调制
      - NLFEM_D_V3: 增加 angle(S_xy) 的 iFFT 得到相位相干空间图, 作为空间门控
        - 通道级: 来自幅度 (与 V2 相同)
        - 空间级: 来自相位差, 突出两模态空间对齐区域

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea'', ir_fea'']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        mid = max(c // 4, 8)
        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.proj_dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False)
        self.channel_attn = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.Sigmoid(),
        )
        self.phase_spatial_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.Sigmoid(),
        )

    def _cross_spectral_enhance(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        p = self.proj_dw(self.proj(primary))
        a = self.proj_dw(self.proj(auxiliary))

        p_fft = torch.fft.rfft2(p.float())
        a_fft = torch.fft.rfft2(a.float())
        cross_spec = p_fft * a_fft.conj()

        cross_amp = cross_spec.abs()
        p_amp = p_fft.abs()
        cross_stat = cross_amp.mean(dim=(-2, -1))
        p_stat = p_amp.mean(dim=(-2, -1))
        attn_input = torch.cat([cross_stat, p_stat], dim=1)
        w_c = self.channel_attn(attn_input).view(B, C, 1, 1).sigmoid()

        cross_spec_weighted = cross_spec * w_c
        spatial_mod = torch.fft.irfft2(cross_spec_weighted, s=(H, W)).to(dtype)
        gate = self.spatial_proj(spatial_mod)

        phase_diff = cross_spec.angle()
        phase_unit = torch.exp(1j * phase_diff)
        phase_spatial = torch.fft.irfft2(phase_unit, s=(H, W)).to(dtype)
        phase_spatial = phase_spatial.abs()
        phase_gate = self.phase_spatial_proj(phase_spatial)

        combined_gate = gate * phase_gate
        return primary * combined_gate + primary

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        out_rgb = self._cross_spectral_enhance(rgb_fea, ir_fea)
        out_ir = self._cross_spectral_enhance(ir_fea, rgb_fea)
        return [out_rgb, out_ir]


# ===========================================================================
# _CMFCA_V2 - Cross-Modal Frequency Cross-Attention V2 (动态频率掩码版)
# ===========================================================================

class _CMFCA_V2(nn.Module):
    """Cross-Modal Frequency Cross-Attention V2 (动态频率掩码版).

    在 _CMFCA 基础上的两点核心改进:

      改进1 - 动态频率掩码:
        _CMFCA:    freq_mask = nn.Parameter(ones(1, C, 1, 1))
                   → 静态通道权重, 与输入内容无关, 对所有空间频率一视同仁
        _CMFCA_V2: freq_gate = MLP(cross_amp_stat || q_amp_stat)
                   → 每次前向由互功率谱幅度统计动态生成, 使网络能区分
                     低频（目标轮廓/全局结构）和高频（纹理/噪声）的重要性

      改进2 - V 的注意力权重加权:
        _CMFCA:    rgb_output = project_out(ir_v * rgb_out)
                   → 逐元素乘法门控, 缺乏归一化, 接近逐位置缩放
        _CMFCA_V2: rgb_attn = sigmoid(rgb_out)
                   rgb_output = project_out(ir_v * rgb_attn)
                   → 显式 sigmoid 激活作为注意力权重, 语义更清晰

    跨模态 Q×K 继承自 _CMFCA (rgb_q × ir_k 而非 rgb_q × rgb_k).

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: (rgb_output, ir_output)  each (B, C, H, W)
    """

    def __init__(self, dim, bias=False):
        super().__init__()
        self.norm1 = _LayerNorm(dim, bias=True)
        # 通道扩展保持与 _CMFCA 一致: dim → dim*6 (Q/K/V 各 dim*2)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(
            dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias,
        )
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(dim * 2, bias=True)

        # 改进1: 动态频率门控生成器
        # 输入: 互功率谱幅度统计 || 自功率谱幅度统计, 共 dim*4
        # 输出: 逐通道动态频率门控权重, dim*2
        c_qkv = dim * 2         # 每路 Q/K/V 的通道宽度
        mid = max(c_qkv // 4, 8)
        self.freq_gate_gen_rgb = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c_qkv, bias=False),
        )
        self.freq_gate_gen_ir = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c_qkv, bias=False),
        )

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        B = rgb_fea.shape[0]

        rgb_fea_norm = self.norm1(rgb_fea)
        ir_fea_norm  = self.norm1(ir_fea)

        rgb_hidden = self.to_hidden_dw(self.to_hidden(rgb_fea_norm))
        ir_hidden  = self.to_hidden_dw(self.to_hidden(ir_fea_norm))

        rgb_q, rgb_k, rgb_v = rgb_hidden.chunk(3, dim=1)  # 每个 (B, dim*2, H, W)
        ir_q,  ir_k,  ir_v  = ir_hidden.chunk(3, dim=1)

        input_dtype = rgb_q.dtype

        # FFT
        rgb_q_fft = torch.fft.rfft2(rgb_q.float())   # (B, dim*2, H, W//2+1) complex
        ir_k_fft  = torch.fft.rfft2(ir_k.float())
        ir_q_fft  = torch.fft.rfft2(ir_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())

        # 跨模态 Q×K (继承自 _CMFCA: rgb_q × ir_k 而非 rgb_q × rgb_k)
        rgb_cross = rgb_q_fft * ir_k_fft   # (B, dim*2, H, W//2+1) complex
        ir_cross  = ir_q_fft * rgb_k_fft

        # 改进1: 动态频率掩码
        # 从互功率谱幅度统计 + 自功率谱幅度统计联合生成逐通道门控权重
        rgb_cross_amp = rgb_cross.abs().mean(dim=(-2, -1))    # (B, dim*2)
        rgb_q_amp     = rgb_q_fft.abs().mean(dim=(-2, -1))   # (B, dim*2)
        rgb_gate_ctx  = torch.cat([rgb_cross_amp, rgb_q_amp], dim=1)   # (B, dim*4)
        rgb_gate = self.freq_gate_gen_rgb(rgb_gate_ctx).view(B, -1, 1, 1).sigmoid()  # (B, dim*2, 1, 1)

        ir_cross_amp = ir_cross.abs().mean(dim=(-2, -1))
        ir_q_amp     = ir_q_fft.abs().mean(dim=(-2, -1))
        ir_gate_ctx  = torch.cat([ir_cross_amp, ir_q_amp], dim=1)
        ir_gate = self.freq_gate_gen_ir(ir_gate_ctx).view(B, -1, 1, 1).sigmoid()

        # 动态门控调制频域跨模态注意力
        rgb_cross = rgb_cross * rgb_gate
        ir_cross  = ir_cross * ir_gate

        # 逆变换回空间域
        rgb_out = torch.fft.irfft2(rgb_cross, s=(rgb_q.shape[2], rgb_q.shape[3])).to(input_dtype)
        ir_out  = torch.fft.irfft2(ir_cross, s=(ir_q.shape[2], ir_q.shape[3])).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out  = self.norm(ir_out)

        # 改进2: sigmoid 注意力权重加权 V
        rgb_attn = rgb_out.sigmoid()
        ir_attn  = ir_out.sigmoid()

        rgb_output = self.project_out(ir_v * rgb_attn)
        ir_output  = self.project_out(rgb_v * ir_attn)
        return rgb_output, ir_output


# ===========================================================================
# FDFTM_CM - Frequency Domain Feature Transform Module with dynamic Cross-Modal gate
# ===========================================================================

class FDFTM_CM(nn.Module):
    """Frequency Domain Feature Transform Module CM (动态跨模态频率门控融合).

    将 _FDCA (自注意力 + 静态 V 门控) 替换为 _CMFCA_V2:
      _CMFCA_V2 核心改进:
        1. 跨模态 Q×K:      rgb_q × ir_k  (真正跨模态, 继承自 _CMFCA)
        2. 动态频率掩码:    由互功率谱幅度统计动态生成, 替代静态参数
        3. sigmoid 权重 V:  显式注意力激活, 替代逐元素乘法

    其余结构 (FDFFN, 双残差, 最终融合) 与 FDFTM/FDFTM_V2 保持一致.

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn  = _CMFCA_V2(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn   = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv  = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu  = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])

        # 第一层残差 (跨模态注意力)
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out  = ir_fea + ir_fea_out

        # 第二层残差 (频域前馈)
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea  = ir_att_out  + self.ffn(self.norm2(ir_att_out))

        # 双流融合为单流
        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# NLFEM_D - Non-Local Feature Enhancement Module (Dual-output, for cascade)
# ===========================================================================

class NLFEM_D(nn.Module):
    """NLFEM with dual-stream output for cascade pipeline (忠实于原论文).

    通过 Key-Value 跨模态注意力和 GAP/GMP 全局池化进行跨模态交互，
    各自残差连接，保持双流输出供下游 FDFTM 合并。

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea'', ir_fea'']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.conv = nn.Conv2d(c, c, kernel_size=1)
        self.key = _CBS(c, 1, 1, 1)
        self.value = _CBS(c, c, 1, 1)
        self.convb = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.conv_half = _CBS(2, 1, 1, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.layernorm = nn.LayerNorm([c, 1, 1])

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        N, C, H, W = rgb_fea.shape
        rgb_conv = self.conv(rgb_fea)
        ir_conv = self.conv(ir_fea)

        # RGB receives info from IR
        rgb_avg = self.avg_pool(rgb_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_max = self.max_pool(rgb_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_key = self.key(rgb_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        ir_value = self.value(ir_fea).contiguous().view(N, 1, C, -1)

        rgb_fea_ = torch.matmul(ir_value, rgb_key).contiguous().view(N, C, 1, 1)
        rgb_fea_avg = torch.matmul(rgb_avg, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_max = torch.matmul(rgb_max, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_cat = torch.cat([rgb_fea_avg, rgb_fea_max], 1)
        out_rgb = self.layernorm(self.convb(rgb_fea_)).sigmoid() * self.conv_half(rgb_fea_cat) + rgb_fea

        # IR receives info from RGB
        ir_avg = self.avg_pool(ir_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_max = self.max_pool(ir_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_key = self.key(ir_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        rgb_value = self.value(rgb_fea).contiguous().view(N, 1, C, -1)

        ir_fea_ = torch.matmul(rgb_value, ir_key).contiguous().view(N, C, 1, 1)
        ir_fea_avg = torch.matmul(ir_avg, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_max = torch.matmul(ir_max, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_cat = torch.cat([ir_fea_avg, ir_fea_max], 1)
        out_ir = self.layernorm(self.convb(ir_fea_)).sigmoid() * self.conv_half(ir_fea_cat) + ir_fea

        return [out_rgb, out_ir]


# ===========================================================================
# _MBSG - Multi-Band Spectral Gating (多频段频域门控)
# ===========================================================================

class _MBSG(nn.Module):
    """Multi-Band Spectral Gating (多频段跨模态频域门控).

    在 _CMSG 基础上的核心改进: 将频谱分解为低频/高频两个频段,
    对每个频段施加独立的内容自适应门控, 使网络能够区分:
      - 低频 (目标轮廓/热辐射特征): 跨模态结构对齐, 门控倾向保留
      - 高频 (纹理/边缘/噪声):     跨模态互补增强, 门控倾向选择性过滤

    与 _CMSG 的区别:
      _CMSG: 单一全局门控, 所有频率分量获得相同的 τ/bias
      _MBSG: 每个频段有独立的 gate_gen, 低频/高频获得不同的门控策略

    频段划分方式: 可学习的径向频率软掩码
      freq_mag = sqrt(u² + v²) / max_freq  (归一化到 [0, 1])
      low_mask  = sigmoid(-T * (freq_mag - cutoff))
      high_mask = 1 - low_mask
      其中 cutoff 是可学习参数 (sigmoid 归一化), T 控制过渡锐度.

    Parameters:
        dim: 输入通道数
        reduction: SE路径通道压缩比
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(dim // reduction, 8)

        self.gate_gen_low = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),
        )
        self.gate_gen_high = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),
        )

        self.band_cutoff = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()

    def _get_band_masks(self, H, W, device):
        """Create resolution-independent soft band masks from radial frequency."""
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)

        cutoff = self.band_cutoff.sigmoid()
        temperature = 10.0
        low_mask = torch.sigmoid(-temperature * (freq_mag - cutoff))
        return low_mask, 1.0 - low_mask

    def forward(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        params_low = self.gate_gen_low(primary).view(B, 2, C, 1, 1).float()
        tau_low, bias_low = params_low[:, 0], params_low[:, 1]

        params_high = self.gate_gen_high(primary).view(B, 2, C, 1, 1).float()
        tau_high, bias_high = params_high[:, 0], params_high[:, 1]

        p_fft = torch.fft.rfft2(primary.float())
        a_fft = torch.fft.rfft2(auxiliary.float())

        p_amp = p_fft.abs()
        a_amp = a_fft.abs()
        ratio = a_amp / (p_amp + 1e-8)

        gate_low = torch.sigmoid(tau_low * ratio + bias_low)
        gate_high = torch.sigmoid(tau_high * ratio + bias_high)

        low_mask, high_mask = self._get_band_masks(H, W, primary.device)

        gated_fft = p_fft * (gate_low * low_mask + gate_high * high_mask)
        out = torch.fft.irfft2(gated_fft, s=(H, W)).to(dtype)
        return self.act(self.norm(out))


# ===========================================================================
# LFEM_D_V4 - Local Feature Enhancement Module V4 (MBSG 多频段版)
# ===========================================================================

class LFEM_D_V4(nn.Module):
    """LFEM with Multi-Band Spectral Gating, dual-stream output.

    与 LFEM_D_V2 的区别:
      LFEM_D_V2: 使用 _CMSG (单频段跨模态频域门控)
      LFEM_D_V4: 使用 _MBSG (多频段跨模态频域门控)

    多频段门控允许局部特征增强在不同频段采用不同策略:
      低频: 保留结构性跨模态一致特征
      高频: 选择性增强互补纹理/边缘, 抑制噪声

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea', ir_fea']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.mbsg = _MBSG(c)
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)

    def _enhance(self, primary, auxiliary):
        fea0 = self.CBSk1(primary)
        fea1 = self.CBSk3(fea0)
        fea2 = self.dconv(fea0)
        fea3 = self.mbsg(fea0, auxiliary)
        fea4 = self.dwconv(fea0)
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + primary

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        return [self._enhance(rgb_fea, ir_fea), self._enhance(ir_fea, rgb_fea)]


# ===========================================================================
# NLFEM_D_V4 - Band-Decomposed Cross-Spectral Non-Local Enhancement
# ===========================================================================

class NLFEM_D_V4(nn.Module):
    """Band-Decomposed Cross-Spectral Non-Local Enhancement (频段分解的跨谱非局部增强).

    解决 NLFEM_D 和 NLFEM_D_V2 的不足:
      NLFEM_D:    GAP + rank-1 matmul, 全空间域, 丢弃全部频率信息
      NLFEM_D_V2: 全频谱互相关 + 单一通道注意力, 无频段区分
      NLFEM_D_V4: 频段分解互相关 + 每频段独立通道注意力 + 自适应频段混合

    核心创新:
      1. 将互功率谱 S = X_p · X_a* 分解到低频/高频两个频段
      2. 每个频段有独立的通道注意力 MLP, 提取频段特定的跨模态相关性
      3. 自适应频段混合权重, 动态平衡低频(结构)和高频(细节)的贡献
      4. 可学习频段边界, 网络自动发现最优频率分割点

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: [rgb_fea'', ir_fea'']  each (B, C, H, W)
    """

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels
        mid = max(c // 4, 8)

        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.proj_dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False)

        self.channel_attn_low = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )
        self.channel_attn_high = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )

        self.band_mix = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, 2, bias=False),
        )

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.Sigmoid(),
        )

        self.band_cutoff = nn.Parameter(torch.tensor(0.0))

    def _get_band_masks(self, H, W, device):
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.band_cutoff.sigmoid()
        temperature = 10.0
        low = torch.sigmoid(-temperature * (freq_mag - cutoff))
        return low, 1.0 - low

    def _cross_spectral_enhance(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        p = self.proj_dw(self.proj(primary))
        a = self.proj_dw(self.proj(auxiliary))

        p_fft = torch.fft.rfft2(p.float())
        a_fft = torch.fft.rfft2(a.float())

        cross_spec = p_fft * a_fft.conj()
        low_mask, high_mask = self._get_band_masks(H, W, primary.device)

        cross_low = cross_spec * low_mask
        cross_high = cross_spec * high_mask

        cross_low_stat = cross_low.abs().mean(dim=(-2, -1))
        p_low_stat = (p_fft * low_mask).abs().mean(dim=(-2, -1))
        w_low = self.channel_attn_low(
            torch.cat([cross_low_stat, p_low_stat], dim=1)
        ).view(B, C, 1, 1).sigmoid()

        cross_high_stat = cross_high.abs().mean(dim=(-2, -1))
        p_high_stat = (p_fft * high_mask).abs().mean(dim=(-2, -1))
        w_high = self.channel_attn_high(
            torch.cat([cross_high_stat, p_high_stat], dim=1)
        ).view(B, C, 1, 1).sigmoid()

        global_stat = torch.cat([
            cross_low_stat.mean(dim=1, keepdim=True).expand_as(cross_low_stat),
            cross_high_stat.mean(dim=1, keepdim=True).expand_as(cross_high_stat),
        ], dim=1)
        band_weights = self.band_mix(global_stat).softmax(dim=1)
        w_band_low = band_weights[:, 0:1].view(B, 1, 1, 1)
        w_band_high = band_weights[:, 1:2].view(B, 1, 1, 1)

        weighted = cross_low * w_low * w_band_low + cross_high * w_high * w_band_high

        spatial_mod = torch.fft.irfft2(weighted, s=(H, W)).to(dtype)
        gate = self.spatial_proj(spatial_mod)
        return primary * gate + primary

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x
        out_rgb = self._cross_spectral_enhance(rgb_fea, ir_fea)
        out_ir = self._cross_spectral_enhance(ir_fea, rgb_fea)
        return [out_rgb, out_ir]


# ===========================================================================
# _CMFCA_V3 - Band-Decomposed Cross-Modal Frequency Cross-Attention
# ===========================================================================

class _CMFCA_V3(nn.Module):
    """Band-Decomposed Cross-Modal Frequency Cross-Attention (频段分解跨模态频域交叉注意力).

    在 _CMFCA_V2 基础上的核心改进:
      _CMFCA_V2: 从全局频谱统计生成单一动态门控, 所有频率分量共享
      _CMFCA_V3: 低频/高频分别提取统计量, 分别生成独立的动态门控

    理论动机:
      - 低频 Q×K 跨模态乘积: 编码全局结构的跨模态对齐关系
        → 应施加较强门控, 确保结构一致性
      - 高频 Q×K 跨模态乘积: 编码纹理/边缘的互补关系
        → 应施加更保守的门控, 避免 IR 高频噪声污染 RGB 细节

    其余设计继承自 _CMFCA_V2:
      - 跨模态 Q×K (rgb_q × ir_k, 而非自注意力)
      - sigmoid 注意力加权 V

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: (rgb_output, ir_output)  each (B, C, H, W)
    """

    def __init__(self, dim, bias=False):
        super().__init__()
        self.norm1 = _LayerNorm(dim, bias=True)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(
            dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias,
        )
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(dim * 2, bias=True)

        c_qkv = dim * 2
        mid = max(c_qkv // 4, 8)

        self.freq_gate_low_rgb = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False),
        )
        self.freq_gate_low_ir = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False),
        )
        self.freq_gate_high_rgb = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False),
        )
        self.freq_gate_high_ir = nn.Sequential(
            nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False),
        )

        self.band_cutoff = nn.Parameter(torch.tensor(0.0))

    def _get_band_masks(self, H, W, device):
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.band_cutoff.sigmoid()
        temperature = 10.0
        low = torch.sigmoid(-temperature * (freq_mag - cutoff))
        return low, 1.0 - low

    def _band_gate(self, cross_fft, q_fft, low_mask, high_mask, gate_low_fn, gate_high_fn, B):
        """Generate per-band dynamic gates and apply them."""
        cross_low_amp = (cross_fft * low_mask).abs().mean(dim=(-2, -1))
        q_low_amp = (q_fft * low_mask).abs().mean(dim=(-2, -1))
        g_low = gate_low_fn(torch.cat([cross_low_amp, q_low_amp], dim=1)).view(B, -1, 1, 1).sigmoid()

        cross_high_amp = (cross_fft * high_mask).abs().mean(dim=(-2, -1))
        q_high_amp = (q_fft * high_mask).abs().mean(dim=(-2, -1))
        g_high = gate_high_fn(torch.cat([cross_high_amp, q_high_amp], dim=1)).view(B, -1, 1, 1).sigmoid()

        return cross_fft * low_mask * g_low + cross_fft * high_mask * g_high

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        B = rgb_fea.shape[0]
        H, W = rgb_fea.shape[2], rgb_fea.shape[3]

        rgb_hidden = self.to_hidden_dw(self.to_hidden(self.norm1(rgb_fea)))
        ir_hidden = self.to_hidden_dw(self.to_hidden(self.norm1(ir_fea)))

        rgb_q, rgb_k, rgb_v = rgb_hidden.chunk(3, dim=1)
        ir_q, ir_k, ir_v = ir_hidden.chunk(3, dim=1)

        input_dtype = rgb_q.dtype

        rgb_q_fft = torch.fft.rfft2(rgb_q.float())
        ir_k_fft = torch.fft.rfft2(ir_k.float())
        ir_q_fft = torch.fft.rfft2(ir_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())

        rgb_cross = rgb_q_fft * ir_k_fft
        ir_cross = ir_q_fft * rgb_k_fft

        low_mask, high_mask = self._get_band_masks(H, W, rgb_fea.device)
        low_mask = low_mask.unsqueeze(0).unsqueeze(0)
        high_mask = high_mask.unsqueeze(0).unsqueeze(0)

        rgb_cross_gated = self._band_gate(
            rgb_cross, rgb_q_fft, low_mask, high_mask,
            self.freq_gate_low_rgb, self.freq_gate_high_rgb, B,
        )
        ir_cross_gated = self._band_gate(
            ir_cross, ir_q_fft, low_mask, high_mask,
            self.freq_gate_low_ir, self.freq_gate_high_ir, B,
        )

        rgb_out = torch.fft.irfft2(rgb_cross_gated, s=(H, W)).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_cross_gated, s=(H, W)).to(input_dtype)

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        rgb_attn = rgb_out.sigmoid()
        ir_attn = ir_out.sigmoid()

        rgb_output = self.project_out(ir_v * rgb_attn)
        ir_output = self.project_out(rgb_v * ir_attn)
        return rgb_output, ir_output


# ===========================================================================
# FDFTM_V5 - Frequency Domain Feature Transform V5 (多频段分解版)
# ===========================================================================

class FDFTM_V5(nn.Module):
    """Frequency Domain Feature Transform Module V5 (多频段分解跨模态融合).

    使用 _CMFCA_V3 (频段分解跨模态频域交叉注意力) 替换 _CMFCA_V2,
    实现低频/高频独立门控的跨模态频域融合.

    与 FDFTM_CM 的区别:
      FDFTM_CM: _CMFCA_V2 (单一动态门控, 全频共享)
      FDFTM_V5: _CMFCA_V3 (频段分解门控, 低频/高频独立策略)

    其余结构 (FDFFN, 双残差, 最终融合) 保持一致.

    Input:  [rgb_fea, ir_fea]  each (B, C, H, W)
    Output: fused tensor (B, C, H, W)
    """

    def __init__(self, dim):
        super().__init__()
        bias = False
        self.attn = _CMFCA_V3(dim, bias)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            rgb_fea, ir_fea = x[0], x[1]
        else:
            rgb_fea, ir_fea = x, x

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])

        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out

        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        return self.relu(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))


# ===========================================================================
# V5/V6 Experimental Cascade - non-breaking additions
# ===========================================================================


class _FusionRegularizationMixin:
    """Store lightweight differentiable regularization scalars for the current forward."""

    def _init_regularization_state(self):
        self._fusion_regularization = {}

    def __getstate__(self):
        # Exclude transient forward caches so EMA deepcopy does not capture non-leaf tensors.
        state = self.__dict__.copy()
        state["_fusion_regularization"] = {}
        return state

    def _set_regularization_terms(self, **terms):
        self._fusion_regularization = {k: v for k, v in terms.items() if isinstance(v, torch.Tensor)}

    def get_fusion_regularization(self, reset=True):
        terms = getattr(self, "_fusion_regularization", {})
        if reset:
            self._fusion_regularization = {}
        return terms


class _MBSG_V2(_FusionRegularizationMixin, nn.Module):
    """Stabilized multi-band spectral gating with log-ratio modulation."""

    def __init__(self, dim, reduction=4, gate_margin=0.08, cutoff_bounds=(0.15, 0.85)):
        nn.Module.__init__(self)
        self._init_regularization_state()

        mid = max(dim // reduction, 8)
        self.gate_gen_low = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),
        )
        self.gate_gen_high = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, dim * 2, bias=False),
        )
        self.band_cutoff = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()
        self.gate_margin = gate_margin
        self.cutoff_bounds = cutoff_bounds

    def _get_band_masks(self, H, W, device):
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.band_cutoff.sigmoid()
        low_mask = torch.sigmoid(-10.0 * (freq_mag - cutoff))
        return low_mask, 1.0 - low_mask

    def forward(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        params_low = self.gate_gen_low(primary).view(B, 2, C, 1, 1).float()
        tau_low, bias_low = params_low[:, 0], params_low[:, 1]
        params_high = self.gate_gen_high(primary).view(B, 2, C, 1, 1).float()
        tau_high, bias_high = params_high[:, 0], params_high[:, 1]

        p_fft = torch.fft.rfft2(primary.float())
        a_fft = torch.fft.rfft2(auxiliary.float())
        p_amp = p_fft.abs()
        a_amp = a_fft.abs()
        ratio = torch.log(a_amp + 1e-6) - torch.log(p_amp + 1e-6)

        gate_low = torch.sigmoid(tau_low * ratio + bias_low)
        gate_high = torch.sigmoid(tau_high * ratio + bias_high)

        low_mask, high_mask = self._get_band_masks(H, W, primary.device)
        low_mask_4d = low_mask.unsqueeze(0).unsqueeze(0)
        high_mask_4d = high_mask.unsqueeze(0).unsqueeze(0)

        gated_fft = p_fft * (gate_low * low_mask_4d + gate_high * high_mask_4d)
        out = torch.fft.irfft2(gated_fft, s=(H, W)).to(dtype)

        energy = gated_fft.abs().pow(2)
        low_energy = (energy * low_mask_4d).mean()
        high_energy = (energy * high_mask_4d).mean()
        total_energy = low_energy + high_energy + 1e-6
        low_ratio = low_energy / total_energy
        high_ratio = high_energy / total_energy
        cutoff = self.band_cutoff.sigmoid()
        cutoff_low, cutoff_high = self.cutoff_bounds

        self._set_regularization_terms(
            spectral=F.relu(self.gate_margin - low_ratio) + F.relu(self.gate_margin - high_ratio),
            gate=F.relu(self.gate_margin - gate_low.mean()) + F.relu(self.gate_margin - gate_high.mean()),
            cutoff=F.relu(cutoff_low - cutoff) + F.relu(cutoff - cutoff_high),
        )
        return self.act(self.norm(out))


class LFEM_D_V5(_FusionRegularizationMixin, nn.Module):
    """LFEM with stabilized multi-band spectral gating and aux-loss metadata."""

    def __init__(self, in_channels):
        nn.Module.__init__(self)
        self._init_regularization_state()
        c = in_channels
        self.CBSk1 = _CBS(c, c, 1, 1)
        self.CBSk3 = _CBS(c, c, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.mbsg = _MBSG_V2(c)
        self.dwconv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.CBS4C = _CBS(4 * c, c, 1, 1)

    def _enhance(self, primary, auxiliary):
        fea0 = self.CBSk1(primary)
        fea1 = self.CBSk3(fea0)
        fea2 = self.dconv(fea0)
        fea3 = self.mbsg(fea0, auxiliary)
        aux_terms = self.mbsg.get_fusion_regularization(reset=True)
        fea4 = self.dwconv(fea0)
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        fea_cat = _channel_shuffle(fea_cat, min(32, fea_cat.size(1)))
        return self.CBS4C(fea_cat) + primary, aux_terms

    def forward(self, x):
        rgb_fea, ir_fea = (x[0], x[1]) if isinstance(x, (list, tuple)) else (x, x)
        out_rgb, reg_rgb = self._enhance(rgb_fea, ir_fea)
        out_ir, reg_ir = self._enhance(ir_fea, rgb_fea)
        self._fusion_regularization = {
            key: 0.5 * (reg_rgb[key] + reg_ir[key])
            for key in reg_rgb.keys() & reg_ir.keys()
        }
        return [out_rgb, out_ir]

    def get_fusion_regularization(self, reset=True):
        terms = self._fusion_regularization
        if reset:
            self._fusion_regularization = {}
        return terms


class NLFEM_D_V5(_FusionRegularizationMixin, nn.Module):
    """Cross-spectral enhancement with channel-aware band mixing and signed gating."""

    def __init__(self, in_channels, gate_margin=0.08, cutoff_bounds=(0.15, 0.85)):
        nn.Module.__init__(self)
        self._init_regularization_state()
        c = in_channels
        mid = max(c // 4, 8)

        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.proj_dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False)
        self.channel_attn_low = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )
        self.channel_attn_high = nn.Sequential(
            nn.Linear(c * 2, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, c, bias=False),
        )
        self.band_mix = nn.Sequential(
            nn.Linear(c * 4, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, 2, bias=False),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.Tanh(),
        )

        self.band_cutoff = nn.Parameter(torch.tensor(0.0))
        self.gate_margin = gate_margin
        self.cutoff_bounds = cutoff_bounds

    def _get_band_masks(self, H, W, device):
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.band_cutoff.sigmoid()
        low = torch.sigmoid(-10.0 * (freq_mag - cutoff))
        return low, 1.0 - low

    def _cross_spectral_enhance(self, primary, auxiliary):
        B, C, H, W = primary.shape
        dtype = primary.dtype

        p = self.proj_dw(self.proj(primary))
        a = self.proj_dw(self.proj(auxiliary))
        p_fft = torch.fft.rfft2(p.float())
        a_fft = torch.fft.rfft2(a.float())

        cross_spec = p_fft * a_fft.conj()
        low_mask, high_mask = self._get_band_masks(H, W, primary.device)
        low_mask_4d = low_mask.unsqueeze(0).unsqueeze(0)
        high_mask_4d = high_mask.unsqueeze(0).unsqueeze(0)

        cross_low = cross_spec * low_mask_4d
        cross_high = cross_spec * high_mask_4d
        cross_low_stat = cross_low.abs().mean(dim=(-2, -1))
        p_low_stat = (p_fft * low_mask_4d).abs().mean(dim=(-2, -1))
        cross_high_stat = cross_high.abs().mean(dim=(-2, -1))
        p_high_stat = (p_fft * high_mask_4d).abs().mean(dim=(-2, -1))

        w_low = self.channel_attn_low(torch.cat([cross_low_stat, p_low_stat], dim=1)).view(B, C, 1, 1).sigmoid()
        w_high = self.channel_attn_high(torch.cat([cross_high_stat, p_high_stat], dim=1)).view(B, C, 1, 1).sigmoid()

        band_ctx = torch.cat([cross_low_stat, p_low_stat, cross_high_stat, p_high_stat], dim=1)
        band_weights = self.band_mix(band_ctx).softmax(dim=1)
        w_band_low = band_weights[:, 0:1].view(B, 1, 1, 1)
        w_band_high = band_weights[:, 1:2].view(B, 1, 1, 1)

        weighted = cross_low * w_low * w_band_low + cross_high * w_high * w_band_high
        spatial_mod = torch.fft.irfft2(weighted, s=(H, W)).to(dtype)
        gate = self.spatial_proj(spatial_mod)

        low_energy = (weighted.abs().pow(2) * low_mask_4d).mean()
        high_energy = (weighted.abs().pow(2) * high_mask_4d).mean()
        total_energy = low_energy + high_energy + 1e-6
        cutoff = self.band_cutoff.sigmoid()
        cutoff_low, cutoff_high = self.cutoff_bounds
        reg = {
            "spectral": F.relu(self.gate_margin - low_energy / total_energy) + F.relu(self.gate_margin - high_energy / total_energy),
            "gate": F.relu(self.gate_margin - w_band_low.mean()) + F.relu(self.gate_margin - w_band_high.mean()) + 0.1 * gate.abs().mean(),
            "cutoff": F.relu(cutoff_low - cutoff) + F.relu(cutoff - cutoff_high),
        }
        return primary * (1.0 + gate), reg

    def forward(self, x):
        rgb_fea, ir_fea = (x[0], x[1]) if isinstance(x, (list, tuple)) else (x, x)
        out_rgb, reg_rgb = self._cross_spectral_enhance(rgb_fea, ir_fea)
        out_ir, reg_ir = self._cross_spectral_enhance(ir_fea, rgb_fea)
        self._fusion_regularization = {
            key: 0.5 * (reg_rgb[key] + reg_ir[key])
            for key in reg_rgb.keys() & reg_ir.keys()
        }
        return [out_rgb, out_ir]

    def get_fusion_regularization(self, reset=True):
        terms = self._fusion_regularization
        if reset:
            self._fusion_regularization = {}
        return terms


class _CMFCA_V4(_FusionRegularizationMixin, nn.Module):
    """Conjugate cross-spectral attention with per-band gate summaries."""

    def __init__(self, dim, bias=False, gate_margin=0.08, cutoff_bounds=(0.15, 0.85)):
        nn.Module.__init__(self)
        self._init_regularization_state()
        self.norm1 = _LayerNorm(dim, bias=True)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _LayerNorm(dim * 2, bias=True)

        c_qkv = dim * 2
        mid = max(c_qkv // 4, 8)
        self.freq_gate_low_rgb = nn.Sequential(nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False))
        self.freq_gate_low_ir = nn.Sequential(nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False))
        self.freq_gate_high_rgb = nn.Sequential(nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False))
        self.freq_gate_high_ir = nn.Sequential(nn.Linear(c_qkv * 2, mid, bias=False), nn.SiLU(), nn.Linear(mid, c_qkv, bias=False))

        self.band_cutoff = nn.Parameter(torch.tensor(0.0))
        self.gate_margin = gate_margin
        self.cutoff_bounds = cutoff_bounds

    def _get_band_masks(self, H, W, device):
        freq_h = torch.fft.fftfreq(H, device=device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(W, device=device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.band_cutoff.sigmoid()
        low = torch.sigmoid(-10.0 * (freq_mag - cutoff))
        return low, 1.0 - low

    def _band_gate(self, cross_fft, q_fft, low_mask, high_mask, gate_low_fn, gate_high_fn, B):
        cross_low_amp = (cross_fft * low_mask).abs().mean(dim=(-2, -1))
        q_low_amp = (q_fft * low_mask).abs().mean(dim=(-2, -1))
        g_low = gate_low_fn(torch.cat([cross_low_amp, q_low_amp], dim=1)).view(B, -1, 1, 1).sigmoid()

        cross_high_amp = (cross_fft * high_mask).abs().mean(dim=(-2, -1))
        q_high_amp = (q_fft * high_mask).abs().mean(dim=(-2, -1))
        g_high = gate_high_fn(torch.cat([cross_high_amp, q_high_amp], dim=1)).view(B, -1, 1, 1).sigmoid()

        return cross_fft * low_mask * g_low + cross_fft * high_mask * g_high, g_low.mean(), g_high.mean()

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        B, _, H, W = rgb_fea.shape

        rgb_hidden = self.to_hidden_dw(self.to_hidden(self.norm1(rgb_fea)))
        ir_hidden = self.to_hidden_dw(self.to_hidden(self.norm1(ir_fea)))
        rgb_q, rgb_k, rgb_v = rgb_hidden.chunk(3, dim=1)
        ir_q, ir_k, ir_v = ir_hidden.chunk(3, dim=1)

        input_dtype = rgb_q.dtype
        rgb_q_fft = torch.fft.rfft2(rgb_q.float())
        ir_k_fft = torch.fft.rfft2(ir_k.float())
        ir_q_fft = torch.fft.rfft2(ir_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())

        rgb_cross = rgb_q_fft * ir_k_fft.conj()
        ir_cross = ir_q_fft * rgb_k_fft.conj()
        low_mask, high_mask = self._get_band_masks(H, W, rgb_fea.device)
        low_mask = low_mask.unsqueeze(0).unsqueeze(0)
        high_mask = high_mask.unsqueeze(0).unsqueeze(0)

        rgb_cross_gated, rgb_low_mean, rgb_high_mean = self._band_gate(
            rgb_cross, rgb_q_fft, low_mask, high_mask, self.freq_gate_low_rgb, self.freq_gate_high_rgb, B
        )
        ir_cross_gated, ir_low_mean, ir_high_mean = self._band_gate(
            ir_cross, ir_q_fft, low_mask, high_mask, self.freq_gate_low_ir, self.freq_gate_high_ir, B
        )

        rgb_out = torch.fft.irfft2(rgb_cross_gated, s=(H, W)).to(input_dtype)
        ir_out = torch.fft.irfft2(ir_cross_gated, s=(H, W)).to(input_dtype)
        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)
        rgb_attn = rgb_out.sigmoid()
        ir_attn = ir_out.sigmoid()

        cutoff = self.band_cutoff.sigmoid()
        cutoff_low, cutoff_high = self.cutoff_bounds
        self._fusion_regularization = {
            "gate": 0.25 * (
                F.relu(self.gate_margin - rgb_low_mean)
                + F.relu(self.gate_margin - rgb_high_mean)
                + F.relu(self.gate_margin - ir_low_mean)
                + F.relu(self.gate_margin - ir_high_mean)
            ),
            "cutoff": F.relu(cutoff_low - cutoff) + F.relu(cutoff - cutoff_high),
        }

        rgb_output = self.project_out(ir_v * rgb_attn)
        ir_output = self.project_out(rgb_v * ir_attn)
        return rgb_output, ir_output

    def get_fusion_regularization(self, reset=True):
        terms = self._fusion_regularization
        if reset:
            self._fusion_regularization = {}
        return terms


class FDFTM_V6(_FusionRegularizationMixin, nn.Module):
    """Conjugate cross-spectral fusion with SiLU output and aux-loss metadata."""

    def __init__(self, dim, gate_margin=0.08):
        nn.Module.__init__(self)
        self._init_regularization_state()
        bias = False
        self.attn = _CMFCA_V4(dim, bias=bias, gate_margin=gate_margin)
        self.norm2 = _LayerNorm(dim, bias=True)
        self.ffn = _FDFFN(dim, ffn_expansion_factor=3, bias=bias)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.act = nn.SiLU()
        self.gate_margin = gate_margin

    def _output_spectral_regularization(self, feat):
        _, _, h, w = feat.shape
        freq_h = torch.fft.fftfreq(h, device=feat.device).unsqueeze(1).abs()
        freq_w = torch.fft.rfftfreq(w, device=feat.device).unsqueeze(0).abs()
        freq_mag = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        freq_mag = freq_mag / (freq_mag.max() + 1e-8)
        cutoff = self.attn.band_cutoff.sigmoid()
        low_mask = torch.sigmoid(-10.0 * (freq_mag - cutoff)).unsqueeze(0).unsqueeze(0)
        high_mask = 1.0 - low_mask

        energy = torch.fft.rfft2(feat.float()).abs().pow(2)
        low_energy = (energy * low_mask).mean()
        high_energy = (energy * high_mask).mean()
        total_energy = low_energy + high_energy + 1e-6
        return F.relu(self.gate_margin - low_energy / total_energy) + F.relu(self.gate_margin - high_energy / total_energy)

    def forward(self, x):
        rgb_fea, ir_fea = (x[0], x[1]) if isinstance(x, (list, tuple)) else (x, x)
        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out

        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))
        fused = self.act(self.conv(torch.cat([rgb_fea, ir_fea], dim=1)))

        attn_terms = self.attn.get_fusion_regularization(reset=True)
        self._fusion_regularization = {
            "spectral": self._output_spectral_regularization(fused),
            "gate": attn_terms.get("gate", fused.new_zeros(())),
            "cutoff": attn_terms.get("cutoff", fused.new_zeros(())),
        }
        return fused

    def get_fusion_regularization(self, reset=True):
        terms = self._fusion_regularization
        if reset:
            self._fusion_regularization = {}
        return terms
