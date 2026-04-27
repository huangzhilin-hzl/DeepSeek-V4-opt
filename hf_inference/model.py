import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal
from functools import lru_cache
from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from kernel import act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn


world_size = 1
rank = 0
block_size = 128
fp4_block_size = 32
default_dtype = torch.bfloat16
scale_fmt = None
scale_dtype = torch.float32


# Shape legend used by the inline comments below:
# B: batch size; S: current sequence length; T: flattened token count B*S.
# D: hidden dim; M: Hyper-Connection copies; I: MoE intermediate dim.
# V/Vp: global/local vocab size; E: routed experts; K: activated experts.
# Te: tokens assigned to one expert; Kwin/Kc: window/compressed top-k lengths.
# H/HL: global/local attention heads; G/GL: global/local output groups.
# HD/RD/ND: head dim / rotary head dim / non-rotary head dim.
# R/O: q_lora_rank / o_lora_rank; W: sliding window; CR: compression ratio.
# C: compressor coefficient, 1 normally and 2 for overlap compression.


@contextmanager
def set_dtype(dtype):
    """Temporarily override torch default dtype, restoring it on exit (even if an exception occurs)."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)

@dataclass
class ModelArgs:
    """Model hyperparameters. Field names match the config JSON keys."""
    # Public full-config references:
    # DeepSeek-V4-Pro:   max_seq_len=1048576, dim=7168,  n_layers=61, n_heads=128, moe_inter_dim=3072, n_routed_experts=384.
    # DeepSeek-V4-Flash: max_seq_len=1048576, dim=4096,  n_layers=43, n_heads=64,  moe_inter_dim=2048, n_routed_experts=256.
    # Shared public fields: vocab_size=129280, n_hash_layers=3, n_mtp_layers=1, n_activated_experts=6,
    # n_shared_experts=1, head_dim=512, rope_head_dim=64, o_lora_rank=1024, window_size=128,
    # original_seq_len=65536, rope_factor=16, compress_rope_theta=160000, swiglu_limit=10.0, expert_dtype="fp4".
    # Public compress_ratios formulas: Pro=(128, 128) + (4, 128) * 29 + (4, 0); Flash=(0, 0) + (4, 128) * 20 + (4, 0).
    # This file's defaults below are a small smoke-test config unless explicitly overwritten from a JSON config.
    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 1
    n_heads: int = 64
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.
    swiglu_limit: float = 0.
    # mqa
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: Tuple[int] = (0, 0, 4, 128, 4, 128, 4, 0)
    # yarn
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # index
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    # hc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6


class ParallelEmbedding(nn.Module):
    """Embedding sharded along the vocab dimension. Each rank holds vocab_size // world_size rows.
    Out-of-range indices are zero-masked before all_reduce to combine partial embeddings."""
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        # Public configs: Pro embedding [129280, 7168]; Flash embedding [129280, 4096].
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0, f"Vocabulary size must be divisible by world size (world_size={world_size})"
        self.part_vocab_size = (vocab_size // world_size)
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S] token ids, or any token-id tensor whose last dims are preserved.
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)  # [B, S]
            x = x - self.vocab_start_idx  # [B, S], shifted into local vocab range
            x[mask] = 0
        y = F.embedding(x, self.weight)  # [B, S, D]
        if world_size > 1:
            y[mask] = 0
            dist.all_reduce(y)  # [B, S, D], sum local shard results
        return y


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Dispatches to fp4_gemm / fp8_gemm / F.linear based on weight dtype.
    For quantized weights, x is first quantized to FP8 via act_quant."""
    assert bias is None
    # x: [..., IN]; weight: [OUT, IN] or packed FP4 [OUT, IN/2]; return: [..., OUT].

    if weight.dtype == torch.float4_e2m1fn_x2:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)  # x: [..., IN] quantized; s: block scales
        return fp4_gemm(x, s, weight, weight.scale, scale_dtype)  # [..., OUT]
    elif weight.dtype == torch.float8_e4m3fn:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)  # x: [..., IN] quantized; s: block scales
        return fp8_gemm(x, s, weight, weight.scale, scale_dtype)  # [..., OUT]
    else:
        return F.linear(x, weight)  # [..., OUT]


class Linear(nn.Module):
    """Linear layer supporting BF16, FP8, and FP4 weight formats with per-block scaling."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        # Public configs use FP8 e4m3 weights for most Linear layers and FP4 routed experts
        # (expert_dtype="fp4"). Scale tensors use ue8m0 / torch.float8_e8m0fnu.
        self.in_features = in_features
        self.out_features = out_features
        dtype = dtype or default_dtype
        if dtype == torch.float4_e2m1fn_x2:
            # FP4: weight is [out, in//2] in float4_e2m1fn_x2, logically [out, in] in fp4
            # Scale is [out, in//32] in float8_e8m0fnu (1 scale per 32 fp4 elements along K)
            self.weight = nn.Parameter(torch.empty(out_features, in_features // 2, dtype=torch.float4_e2m1fn_x2))
            scale_out_features = out_features
            scale_in_features = in_features // fp4_block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        elif dtype == torch.float8_e4m3fn:
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        else:
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            self.register_parameter("scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)  # [..., out_features]


class ColumnParallelLinear(Linear):
    """Shards output dim across TP ranks. No all-reduce needed on output."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        # Public examples: wq_b output is Pro 128*512=65536, Flash 64*512=32768 before TP sharding.
        # wo_a output is Pro 16*1024=16384, Flash 8*1024=8192 before TP sharding.
        assert out_features % world_size == 0, f"Output features must be divisible by world size (world_size={world_size})"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)  # [..., out_features/world_size]


class RowParallelLinear(Linear):
    """Shards input dim across TP ranks. All-reduce on output to sum partial results."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        # Public wo_b examples: input is Pro 16*1024=16384, Flash 8*1024=8192 before TP sharding;
        # output hidden dim is Pro 7168, Flash 4096.
        assert in_features % world_size == 0, f"Input features must be divisible by world size (world_size={world_size})"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features/world_size]
        y = linear(x, self.weight, None)  # [..., out_features], partial sum from this TP rank
        if world_size > 1:
            y = y.float()  # [..., out_features]
            dist.all_reduce(y)  # [..., out_features], summed across TP ranks
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)  # [..., out_features]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # Public norm dims include hidden Pro/Flash 7168/4096, q_lora 1536/1024, and head_dim 512.
        self.dim = dim
        self.eps = eps
        # rmsnorm in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for convenient.
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        # x: [..., D]
        dtype = x.dtype
        x = x.float()  # [..., D]
        var = x.square().mean(-1, keepdim=True)  # [..., 1]
        x = x * torch.rsqrt(var + self.eps)  # [..., D]
        return (self.weight * x).to(dtype)  # [..., D]


@lru_cache(2)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """Precomputes complex exponentials for rotary embeddings with YaRN scaling.
    When original_seq_len > 0, applies frequency interpolation with a smooth
    linear ramp between beta_fast and beta_slow correction ranges."""

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))  # [RD/2]
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)  # [RD/2]
        freqs = freqs / factor * (1 - smooth) + freqs * smooth  # [RD/2]

    t = torch.arange(seqlen)  # [max_seq_len]
    freqs = torch.outer(t, freqs)  # [max_seq_len, RD/2]
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # [max_seq_len, RD/2], complex64
    return freqs_cis  # [max_seq_len, RD/2]


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Applies rotary positional embeddings in-place. Uses conjugate for inverse (de-rotation)."""
    # x: [B, S, RD] for KV/O slices or [B, S, HL, RD] for Q/O slices.
    # freqs_cis: [S, RD/2] during prefill or [1, RD/2] during decode.
    y = x  # same shape as input; updated in-place before return
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))  # [B, S, RD/2] or [B, S, HL, RD/2]
    if inverse:
        freqs_cis = freqs_cis.conj()  # [S, RD/2] or [1, RD/2]
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))  # [1, S, RD/2]
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))  # [1, S, 1, RD/2]
    x = torch.view_as_real(x * freqs_cis).flatten(-2)  # [B, S, RD] or [B, S, HL, RD]
    y.copy_(x)  # [B, S, RD] or [B, S, HL, RD]
    return y  # same shape as input


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Applies randomized Hadamard rotation to spread information across dims before FP8 quant."""
    assert x.dtype == torch.bfloat16
    from fast_hadamard_transform import hadamard_transform
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)  # same shape as x


@lru_cache(1)
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    if start_pos >= window_size - 1:
        start_pos %= window_size
        matrix = torch.cat([torch.arange(start_pos + 1, window_size),  torch.arange(0, start_pos + 1)], dim=0)  # [W]
    elif start_pos > 0:
        matrix = F.pad(torch.arange(start_pos + 1), (0, window_size - start_pos - 1), value=-1)  # [W]
    else:
        base = torch.arange(seqlen).unsqueeze(1)  # [S, 1]
        matrix = (base - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))  # [S, min(S, W)]
        matrix = torch.where(matrix > base, -1, matrix)  # [S, min(S, W)]
    return matrix.unsqueeze(0).expand(bsz, -1, -1)  # [B, 1, W] in decode or [B, S, min(S, W)] in prefill


@lru_cache(2)
def get_compress_topk_idxs(ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int):
    if start_pos > 0:
        matrix = torch.arange(0, (start_pos + 1) // ratio) + offset  # [floor((start_pos+1)/CR)]
    else:
        matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)  # [S, S//CR]
        mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio  # [S, S//CR]
        matrix = torch.where(mask, -1, matrix + offset)  # [S, S//CR]
    return matrix.unsqueeze(0).expand(bsz, -1, -1)  # [B, 1, compressed_K] in decode or [B, S, S//CR] in prefill


class Compressor(nn.Module):
    """Compresses KV cache via learned gated pooling over `compress_ratio` consecutive tokens.
    When overlap=True (ratio==4), uses overlapping windows for smoother compression boundaries."""

    def __init__(self, args: ModelArgs, compress_ratio: int = 4, head_dim: int = 512, rotate: bool = False):
        super().__init__()
        # Public configs: head_dim=512 and rope_head_dim=64 for both Pro and Flash.
        # Pro compress_ratios: [128,128,4,128,...,4,0] over 61 layers; Flash: [0,0,4,128,...,4,0] over 43 layers.
        # CR=4 enables overlap (C=2); CR=128 uses non-overlap compression (C=1).
        self.dim = args.dim
        self.head_dim = head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = head_dim - args.rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        coff = 1 + self.overlap

        self.ape = nn.Parameter(torch.empty(compress_ratio, coff * self.head_dim, dtype=torch.float32))
        # wkv and wgate in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for convenient.
        # When overlap, the first half of dims is for overlapping compression, second half for normal.
        self.wkv = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.wgate = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.norm = RMSNorm(self.head_dim, args.norm_eps)
        self.kv_cache: torch.Tensor = None  # assigned lazily from Attention.kv_cache
        # State buffers for decode-phase incremental compression.
        # With overlap: state[:, :ratio] = overlapping window, state[:, ratio:] = current window.
        self.register_buffer("kv_state", torch.zeros(args.max_batch_size, coff * compress_ratio, coff * self.head_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("score_state", torch.full((args.max_batch_size, coff * compress_ratio, coff * self.head_dim), float("-inf"), dtype=torch.float32), persistent=False)
        self.freqs_cis: torch.Tensor = None

    def overlap_transform(self, tensor: torch.Tensor, value=0):
        # tensor: [B, S//CR, CR, 2*HD]
        b, s, _, _ = tensor.size()
        ratio, d = self.compress_ratio, self.head_dim
        new_tensor = tensor.new_full((b, s, 2 * ratio, d), value)  # [B, S//CR, 2*CR, HD]
        new_tensor[:, :, ratio:] = tensor[:, :, :, d:]  # current-window half: [B, S//CR, CR, HD]
        new_tensor[:, 1:, :ratio] = tensor[:, :-1, :, :d]  # previous-window half: [B, S//CR-1, CR, HD]
        return new_tensor  # [B, S//CR, 2*CR, HD]

    def forward(self, x: torch.Tensor, start_pos: int):
        assert self.kv_cache is not None
        # x: [B, S, D]; in decode S is expected to be 1.
        bsz, seqlen, _ = x.size()
        ratio, overlap, d, rd = self.compress_ratio, self.overlap, self.head_dim, self.rope_head_dim
        dtype = x.dtype
        # compression need fp32
        x = x.float()  # [B, S, D]
        kv = self.wkv(x)  # [B, S, C*HD]
        score = self.wgate(x)  # [B, S, C*HD]
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            offset = ratio if overlap else 0
            if overlap and cutoff >= ratio:
                self.kv_state[:bsz, :ratio] = kv[:, cutoff-ratio : cutoff]  # [B, CR, C*HD]
                self.score_state[:bsz, :ratio] = score[:, cutoff-ratio : cutoff] + self.ape  # [B, CR, C*HD]
            if remainder > 0:
                kv, self.kv_state[:bsz, offset : offset+remainder] = kv.split([cutoff, remainder], dim=1)  # kv: [B, cutoff, C*HD]
                self.score_state[:bsz, offset : offset+remainder] = score[:, cutoff:] + self.ape[:remainder]  # [B, remainder, C*HD]
                score = score[:, :cutoff]  # [B, cutoff, C*HD]
            kv = kv.unflatten(1, (-1, ratio))  # [B, cutoff//CR, CR, C*HD]
            score = score.unflatten(1, (-1, ratio)) + self.ape  # [B, cutoff//CR, CR, C*HD]
            if overlap:
                kv = self.overlap_transform(kv, 0)  # [B, cutoff//CR, 2*CR, HD]
                score = self.overlap_transform(score, float("-inf"))  # [B, cutoff//CR, 2*CR, HD]
            kv = (kv * score.softmax(dim=2)).sum(dim=2)  # [B, cutoff//CR, HD]
        else:
            should_compress = (start_pos + 1) % self.compress_ratio == 0
            score += self.ape[start_pos % ratio]  # [B, 1, C*HD]
            if overlap:
                self.kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)  # [B, C*HD]
                self.score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)  # [B, C*HD]
                if should_compress:
                    kv_state = torch.cat([self.kv_state[:bsz, :ratio, :d], self.kv_state[:bsz, ratio:, d:]], dim=1)  # [B, 2*CR, HD]
                    score_state = torch.cat([self.score_state[:bsz, :ratio, :d], self.score_state[:bsz, ratio:, d:]], dim=1)  # [B, 2*CR, HD]
                    kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)  # [B, 1, HD]
                    self.kv_state[:bsz, :ratio] = self.kv_state[:bsz, ratio:]  # [B, CR, C*HD]
                    self.score_state[:bsz, :ratio] = self.score_state[:bsz, ratio:]  # [B, CR, C*HD]
            else:
                self.kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)  # [B, HD]
                self.score_state[:bsz, start_pos % ratio] = score.squeeze(1)  # [B, HD]
                if should_compress:
                    kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)  # [B, 1, HD]
        if not should_compress:
            return
        kv = self.norm(kv.to(dtype))  # [B, compressed_S, HD]
        if start_pos == 0:
            freqs_cis = self.freqs_cis[:cutoff:ratio]  # [cutoff//CR, RD/2]
        else:
            freqs_cis = self.freqs_cis[start_pos + 1 - self.compress_ratio].unsqueeze(0)  # [1, RD/2]
        apply_rotary_emb(kv[..., -rd:], freqs_cis)  # kv[..., -RD:]: [B, compressed_S, RD]
        if self.rotate:
            kv = rotate_activation(kv)  # [B, compressed_S, HD]
            fp4_act_quant(kv, fp4_block_size, True)  # in-place, [B, compressed_S, HD]
        else:
            act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)  # in-place, [B, compressed_S, ND]
        if start_pos == 0:
            self.kv_cache[:bsz, :seqlen // ratio] = kv  # [B, S//CR, HD]
        else:
            self.kv_cache[:bsz, start_pos // ratio] = kv.squeeze(1)  # [B, HD]
        return kv  # [B, compressed_S, HD]


class Indexer(torch.nn.Module):
    """Selects top-k compressed KV positions for sparse attention via learned scoring.
    Has its own Compressor (with Hadamard rotation) to build compressed KV for scoring."""

    def __init__(self, args: ModelArgs, compress_ratio: int = 4):
        super().__init__()
        # Public configs: index_n_heads=64 and index_head_dim=128 for both variants;
        # index_topk is Pro 1024, Flash 512.
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.weights_proj = ColumnParallelLinear(self.dim, self.n_heads, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim ** -0.5
        self.compress_ratio = compress_ratio

        self.compressor = Compressor(args, compress_ratio, self.head_dim, True)
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len // compress_ratio, self.head_dim), persistent=False)
        self.freqs_cis = None

    def forward(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int):
        # x: [B, S, D]; qr: [B, S, R]; return topk_idxs: [B, S, Kc].
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]  # [S, RD/2]
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        end_pos = start_pos + seqlen
        if self.compressor.kv_cache is None:
            self.compressor.kv_cache = self.kv_cache
            self.compressor.freqs_cis = self.freqs_cis
        q = self.wq_b(qr)  # [B, S, HL*index_HD]
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))  # [B, S, HL, index_HD]
        apply_rotary_emb(q[..., -rd:], freqs_cis)  # q[..., -RD:]: [B, S, HL, RD]
        q = rotate_activation(q)  # [B, S, HL, index_HD]
        # use fp4 simulation for q and kv in indexer
        fp4_act_quant(q, fp4_block_size, True)  # in-place, [B, S, HL, index_HD]
        self.compressor(x, start_pos)  # updates self.kv_cache: [B, end_pos//CR, index_HD]
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)  # [B, S, HL]
        # We performed QAT here, kv could also use fp8 format, though current implementation uses bf16
        index_score = torch.einsum("bshd,btd->bsht", q, self.kv_cache[:bsz, :end_pos // ratio])  # [B, S, HL, end_pos//CR]
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)  # [B, S, end_pos//CR]
        if world_size > 1:
            dist.all_reduce(index_score)  # [B, S, end_pos//CR], summed across index-head shards
        if start_pos == 0:
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio  # [S, S//CR]
            index_score += torch.where(mask, float("-inf"), 0)  # [B, S, S//CR]
        topk_idxs = index_score.topk(min(self.index_topk, end_pos // ratio), dim=-1)[1]  # [B, S, min(index_topk, end_pos//CR)]
        if start_pos == 0:
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio  # [B, S, Kc]
            topk_idxs = torch.where(mask, -1, topk_idxs + offset)  # [B, S, Kc]
        else:
            topk_idxs += offset  # [B, S, Kc]
        return topk_idxs  # [B, S, Kc]


class Attention(nn.Module):
    """Multi-head Latent Attention (MLA) with sliding window + optional KV compression.
    Uses low-rank Q projection (wq_a -> q_norm -> wq_b) and grouped low-rank O projection."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        # Public attention config:
        # Pro:   dim=7168,  n_heads=128, q_lora_rank=1536, o_groups=16, o_lora_rank=1024, head_dim=512, rope_head_dim=64.
        # Flash: dim=4096,  n_heads=64,  q_lora_rank=1024, o_groups=8,  o_lora_rank=1024, head_dim=512, rope_head_dim=64.
        # Both use sliding_window=128, compress_rope_theta=160000, rope_scaling factor=16, original_seq_len=65536.
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = args.head_dim - args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups // world_size
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps

        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))
        self.wq_a = Linear(self.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.wkv = Linear(self.dim, self.head_dim)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        self.wo_a = ColumnParallelLinear(self.n_heads * self.head_dim // self.n_groups, self.n_groups * args.o_lora_rank, dtype=torch.bfloat16)
        self.wo_b = RowParallelLinear(self.n_groups * args.o_lora_rank, self.dim)
        self.softmax_scale = self.head_dim ** -0.5

        if self.compress_ratio:
            self.compressor = Compressor(args, self.compress_ratio, self.head_dim)
            if self.compress_ratio == 4:
                self.indexer = Indexer(args, self.compress_ratio)
            else:
                self.indexer = None

        kv_cache_size = args.window_size + (args.max_seq_len // self.compress_ratio if self.compress_ratio else 0)
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, kv_cache_size, self.head_dim), persistent=False)
        if self.compress_ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            # disable YaRN and use base rope_theta in pure sliding-window attention
            original_seq_len, rope_theta = 0, args.rope_theta
        freqs_cis = precompute_freqs_cis(self.rope_head_dim, args.max_seq_len, original_seq_len,
                                         rope_theta, args.rope_factor, args.beta_fast, args.beta_slow)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int):
        # x: [B, S, D]; return: [B, S, D].
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]  # [S, RD/2]
        win = self.window_size
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        if self.compress_ratio and self.compressor.kv_cache is None:
            self.compressor.kv_cache = self.kv_cache[:, win:]  # [max_B, max_seq_len//CR, HD]
            self.compressor.freqs_cis = self.freqs_cis
            if self.indexer is not None:
                self.indexer.freqs_cis = self.freqs_cis
        # q
        qr = q = self.q_norm(self.wq_a(x))  # [B, S, R]
        q = self.wq_b(q).unflatten(-1, (self.n_local_heads, self.head_dim))  # [B, S, HL, HD]
        q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)  # [B, S, HL, HD]
        apply_rotary_emb(q[..., -rd:], freqs_cis)  # q[..., -RD:]: [B, S, HL, RD]

        # win kv & topk_idxs
        kv = self.wkv(x)  # [B, S, HD]
        kv = self.kv_norm(kv)  # [B, S, HD]
        apply_rotary_emb(kv[..., -rd:], freqs_cis)  # kv[..., -RD:]: [B, S, RD]
        # FP8-simulate non-rope dims to match QAT; rope dims stay bf16 for positional precision
        act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)  # in-place, [B, S, ND]
        topk_idxs = get_window_topk_idxs(win, bsz, seqlen, start_pos)  # [B, S, Kwin]
        if self.compress_ratio:
            offset = kv.size(1) if start_pos == 0 else win  # prefill offset=S, decode offset=W
            if self.indexer is not None:
                compress_topk_idxs = self.indexer(x, qr, start_pos, offset)  # [B, S, Kc]
            else:
                compress_topk_idxs = get_compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)  # [B, S, Kc]
            topk_idxs = torch.cat([topk_idxs, compress_topk_idxs], dim=-1)  # [B, S, Kwin+Kc]
        topk_idxs = topk_idxs.int()  # [B, S, K]

        # compress kv & attn
        if start_pos == 0:
            if seqlen <= win:
                self.kv_cache[:bsz, :seqlen] = kv  # [B, S, HD]
            else:
                cutoff = seqlen % win
                self.kv_cache[:bsz, cutoff: win], self.kv_cache[:bsz, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)  # circular window cache: [B, W, HD]
            if self.compress_ratio:
                if (kv_compress := self.compressor(x, start_pos)) is not None:
                    kv = torch.cat([kv, kv_compress], dim=1)  # [B, S + S//CR, HD]
            # We performed QAT here, kv could also use fp8 format, though current implementation uses bf16
            o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)  # [B, S, HL, HD]
        else:
            self.kv_cache[:bsz, start_pos % win] = kv.squeeze(1)  # [B, HD]
            if self.compress_ratio:
                self.compressor(x, start_pos)  # maybe updates compressed cache segment: [B, HD]
            o = sparse_attn(q, self.kv_cache[:bsz], self.attn_sink, topk_idxs, self.softmax_scale)  # [B, S, HL, HD]
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)  # o[..., -RD:]: [B, S, HL, RD]

        # o
        o = o.view(bsz, seqlen, self.n_local_groups, -1)  # [B, S, GL, (H/G)*HD]
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)  # [GL, O, (H/G)*HD]
        # NOTE: wo_a is FP8 in checkpoint; could do FP8 einsum here for better perf,
        # but using BF16 for simplicity.
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)  # [B, S, GL, O]
        x = self.wo_b(o.flatten(2))  # [B, S, D]
        return x  # [B, S, D]


class Gate(nn.Module):
    """MoE gating: computes expert routing scores and selects top-k experts.
    Supports hash-based routing (first n_hash_layers) where expert indices are
    predetermined per token ID, and score-based routing (remaining layers)."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        # Public MoE gate config:
        # Pro:   n_routed_experts=384, n_activated_experts=6, n_hash_layers=3, route_scale=2.5.
        # Flash: n_routed_experts=256, n_activated_experts=6, n_hash_layers=3, route_scale=1.5.
        # Both use score_func="sqrtsoftplus" and topk_method="noaux_tc" semantics.
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        if self.hash:
            self.tid2eid = nn.Parameter(torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int32), requires_grad=False)
            self.bias = None
        else:
            self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [T, D]; input_ids: [T]; return weights/indices: [T, K].
        scores = linear(x.float(), self.weight.float())  # [T, E]
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)  # [T, E]
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()  # [T, E]
        else:
            scores = F.softplus(scores).sqrt()  # [T, E]
        original_scores = scores  # [T, E]
        # Bias shifts scores for expert selection (topk) but does not affect routing weights.
        if self.bias is not None:
            scores = scores + self.bias  # [T, E]
        if self.hash:
            indices = self.tid2eid[input_ids]  # [T, K]
        else:
            indices = scores.topk(self.topk, dim=-1)[1]  # [T, K]
        weights = original_scores.gather(1, indices)  # [T, K]
        if self.score_func != "softmax":
            weights /= weights.sum(dim=-1, keepdim=True)  # [T, K]
        weights *= self.route_scale  # [T, K]
        return weights, indices  # [T, K], [T, K]


class Expert(nn.Module):
    """Single MoE expert: SwiGLU FFN (w1, w2, w3). Computation in float32 for stability."""
    def __init__(self, dim: int, inter_dim: int, dtype=None, swiglu_limit=0):
        super().__init__()
        # Public routed/shared expert shapes:
        # Pro: D=7168, I=3072; Flash: D=4096, I=2048.
        # Both public configs use expert_dtype="fp4" for routed experts and swiglu_limit=10.0.
        self.w1 = Linear(dim, inter_dim, dtype=dtype)
        self.w2 = Linear(inter_dim, dim, dtype=dtype)
        self.w3 = Linear(dim, inter_dim, dtype=dtype)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [Te, D]; weights: [Te, 1] when called from a selected expert.
        dtype = x.dtype
        gate = self.w1(x).float()  # [Te, I]
        up = self.w3(x).float()  # [Te, I]
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)  # [Te, I]
            gate = torch.clamp(gate, max=self.swiglu_limit)  # [Te, I]
        x = F.silu(gate) * up  # [Te, I]
        if weights is not None:
            x = weights * x  # [Te, I]
        return self.w2(x.to(dtype))  # [Te, D]


class MoE(nn.Module):
    """Mixture-of-Experts: gate routes each token to top-k routed experts + 1 shared expert.
    Experts are sharded across TP ranks; each rank handles n_routed_experts // world_size experts."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        # Public MoE config:
        # Pro:   E=384, K=6, I=3072, route_scale=2.5, first 3 layers hash-routed.
        # Flash: E=256, K=6, I=2048, route_scale=1.5, first 3 layers hash-routed.
        # Both have n_shared_experts=1 and expert_dtype="fp4" for routed experts.
        self.layer_id = layer_id
        self.dim = args.dim
        assert args.n_routed_experts % world_size == 0, f"Number of experts must be divisible by world size (world_size={world_size})"
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(layer_id, args)
        expert_dtype = torch.float4_e2m1fn_x2 if args.expert_dtype == "fp4" else None
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim, dtype=expert_dtype, swiglu_limit=args.swiglu_limit) if self.experts_start_idx <= i < self.experts_end_idx else None
                                       for i in range(self.n_routed_experts)])
        assert args.n_shared_experts == 1
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D]; input_ids: [B, S].
        shape = x.size()  # [B, S, D]
        x = x.view(-1, self.dim)  # [T, D]
        weights, indices = self.gate(x, input_ids.flatten())  # weights/indices: [T, K]
        y = torch.zeros_like(x, dtype=torch.float32)  # [T, D]
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()  # E counts
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)  # idx/top: [Te]
            y[idx] += expert(x[idx], weights[idx, top, None])  # x[idx]: [Te, D], weights: [Te, 1]
        if world_size > 1:
            dist.all_reduce(y)  # [T, D], summed across expert shards
        y += self.shared_experts(x)  # [T, D]
        return y.type_as(x).view(shape)  # [B, S, D]


class Block(nn.Module):
    """Transformer block with Hyper-Connections (HC) mixing.
    Instead of a simple residual, HC maintains `hc_mult` copies of the hidden state.
    hc_pre: reduces hc copies -> 1 via learned weighted sum (pre-weights from Sinkhorn).
    hc_post: expands 1 -> hc copies via learned post-weights + combination matrix."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        # Public block config: Pro has 61 blocks, Flash has 43 blocks.
        # Both use hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6.
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_attn_scale = nn.Parameter(torch.empty(3))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3))

    def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        # x: [B, S, M, D]; hc_fn: [(2+M)*M, M*D]; hc_scale: [3]; hc_base: [(2+M)*M].
        shape, dtype = x.size(), x.dtype  # shape=[B, S, M, D]
        x = x.flatten(2).float()  # [B, S, M*D]
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)  # [B, S, 1]
        mixes = F.linear(x, hc_fn) * rsqrt  # [B, S, (2+M)*M]
        pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)  # pre/post: [B, S, M], comb: [B, S, M, M]
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)  # [B, S, D]
        return y.to(dtype), post, comb  # [B, S, D], [B, S, M], [B, S, M, M]

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        # x: [B, S, D]; residual: [B, S, M, D]; post: [B, S, M]; comb: [B, S, M, M].
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)  # [B, S, M, D]
        return y.type_as(x)  # [B, S, M, D]

    def forward(self, x: torch.Tensor, start_pos: int, input_ids: Optional[torch.Tensor]) -> torch.Tensor:
        # x: [B, S, M, D]; input_ids: [B, S]; return: [B, S, M, D].
        residual = x  # [B, S, M, D]
        x, post, comb = self.hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)  # x: [B, S, D]
        x = self.attn_norm(x)  # [B, S, D]
        x = self.attn(x, start_pos)  # [B, S, D]
        x = self.hc_post(x, residual, post, comb)  # [B, S, M, D]

        residual = x  # [B, S, M, D]
        x, post, comb = self.hc_pre(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)  # x: [B, S, D]
        x = self.ffn_norm(x)  # [B, S, D]
        x = self.ffn(x, input_ids)  # [B, S, D]
        x = self.hc_post(x, residual, post, comb)  # [B, S, M, D]
        return x  # [B, S, M, D]


class ParallelHead(nn.Module):

    def __init__(self, vocab_size: int, dim: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6):
        super().__init__()
        # Public LM head shapes: Pro [129280, 7168], Flash [129280, 4096], sharded to [Vp, D] under TP.
        self.vocab_size = vocab_size
        self.dim = dim
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.part_vocab_size = (vocab_size // world_size)
        # lm_head in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for easier computation of logits later.
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim, dtype=torch.float32))

    def get_logits(self, x):
        # x: [B, S, D]; weight: [Vp, D].
        return F.linear(x[:, -1].float(), self.weight)  # [B, Vp]

    def forward(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm: RMSNorm):
        # x: [B, S, M, D]; hc_fn: [M, M*D]; hc_scale: [1]; hc_base: [M].
        x = self.hc_head(x, hc_fn, hc_scale, hc_base)  # [B, S, D]
        logits = self.get_logits(norm(x))  # [B, Vp]
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]  # world_size * [B, Vp]
            dist.all_gather(all_logits, logits)  # each shard: [B, Vp]
            logits = torch.cat(all_logits, dim=-1)  # [B, V]
        return logits  # [B, Vp] single-rank or [B, V] TP

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        # x: [B, S, M, D]; hc_fn: [M, M*D].
        shape, dtype = x.size(), x.dtype  # shape=[B, S, M, D]
        x = x.flatten(2).float()  # [B, S, M*D]
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)  # [B, S, 1]
        mixes = F.linear(x, hc_fn) * rsqrt  # [B, S, M]
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps  # [B, S, M]
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)  # [B, S, D]
        return y.to(dtype)  # [B, S, D]


class MTPBlock(Block):

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__(layer_id, args)
        # Public configs: both Pro and Flash use num_nextn_predict_layers=1.
        # MTP hidden dims follow the base model: Pro D=7168, Flash D=4096, with hc_mult=4.
        self.e_proj = Linear(args.dim, args.dim)
        self.h_proj = Linear(args.dim, args.dim)
        self.enorm = RMSNorm(args.dim, args.norm_eps)
        self.hnorm = RMSNorm(args.dim, args.norm_eps)
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))
        self.embed: ParallelEmbedding = None
        self.head: ParallelHead = None

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, start_pos: int, input_ids: torch.Tensor) -> torch.Tensor:
        # x: [B, S, M, D]; input_ids: [B, S]; return logits: [B, Vp] or [B, V].
        assert self.embed is not None and self.head is not None
        e = self.embed(input_ids)  # [B, S, D]
        e = self.enorm(e)  # [B, S, D]
        x = self.hnorm(x)  # [B, S, M, D]
        x = self.e_proj(e).unsqueeze(2) + self.h_proj(x)  # [B, S, M, D]
        x = super().forward(x, start_pos, input_ids)  # [B, S, M, D]
        logits = self.head(x, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)  # [B, Vp] or [B, V]
        return logits  # [B, Vp] or [B, V]


class Transformer(nn.Module):
    """Full DeepSeek-V4 model: embed -> HC-expand -> N blocks -> HC-head -> logits.
    Sets global state (world_size, rank, default_dtype, scale_fmt, scale_dtype) in __init__."""
    def __init__(self, args: ModelArgs):
        global world_size, rank, default_dtype, scale_fmt, scale_dtype
        # Public full configs:
        # DeepSeek-V4-Pro:
        #   dim=7168, n_layers=61, n_heads=128, q_lora_rank=1536, o_groups=16,
        #   moe_inter_dim=3072, n_routed_experts=384, n_activated_experts=6,
        #   index_topk=1024, route_scale=2.5, compress_ratios=(128,128)+(4,128)*29+(4,0).
        # DeepSeek-V4-Flash:
        #   dim=4096, n_layers=43, n_heads=64, q_lora_rank=1024, o_groups=8,
        #   moe_inter_dim=2048, n_routed_experts=256, n_activated_experts=6,
        #   index_topk=512, route_scale=1.5, compress_ratios=(0,0)+(4,128)*20+(4,0).
        # Shared: vocab_size=129280, max_seq_len=1048576, n_hash_layers=3, n_mtp_layers=1,
        # head_dim=512, rope_head_dim=64, sliding_window=128, rope_factor=16,
        # original_seq_len=65536, compress_rope_theta=160000, expert_dtype="fp4".
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        scale_fmt = "ue8m0" if args.scale_dtype == "fp8" else args.scale_fmt
        scale_dtype = torch.float8_e8m0fnu if args.scale_dtype == "fp8" else torch.float32
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim, self.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim, self.norm_eps, self.hc_eps)
        self.mtp = torch.nn.ModuleList()
        for layer_id in range(args.n_mtp_layers):
            self.mtp.append(MTPBlock(args.n_layers + layer_id, args))
            self.mtp[-1].embed = self.embed
            self.mtp[-1].head = self.head
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0):
        # input_ids: [B, S]; return logits for the last token: [B, Vp] or [B, V].
        h = self.embed(input_ids)  # [B, S, D]
        # Expand to hc_mult copies for Hyper-Connections
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)  # [B, S, M, D]
        for layer in self.layers:
            h = layer(h, start_pos, input_ids)  # [B, S, M, D]
        logits = self.head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)  # [B, Vp] or [B, V]
        return logits  # [B, Vp] or [B, V]


if __name__ == "__main__":
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs(n_hash_layers=0)
    x = torch.randint(0, args.vocab_size, (2, 128))  # [B=2, S=128]
    model = Transformer(args)

    print(model(x).size())  # [2, Vp] or [2, V]
    for i in range(128, 150):
        print(i, model(x[:, 0:1], i).size())  # [2, Vp] or [2, V], decode S=1

    h = torch.randn(2, 128, args.hc_mult, args.dim)  # [B=2, S=128, M, D]
    mtp = model.mtp[0]
    print(mtp(h, 0, x).size())  # [2, Vp] or [2, V]
    print(mtp(h[:, 0:1], 1, x[:, 0:1]).size())  # [2, Vp] or [2, V], decode S=1
