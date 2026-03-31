from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


FP8_MAX = 448.0
MIN_SCALE = 1e-4
GROUP_ALIGNMENT = 128


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    assert x.view(-1).amax().item() > 0
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x64, y64 = x.detach().double(), y.detach().double()
    denominator = (x64 * x64 + y64 * y64).sum()
    denominator_value = float(denominator.item())
    if denominator_value == 0.0:
        return 0.0
    sim = 2 * (x64 * y64).sum() / denominator_value
    return float(1 - sim)


def max_abs_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.detach().float() - y.detach().float()).abs().max().item())


def rmse(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.mean((x.detach().float() - y.detach().float()) ** 2).sqrt().item())


def count_bytes(*tensors) -> int:
    total = 0
    for tensor in tensors:
        if isinstance(tensor, (tuple, list)):
            total += count_bytes(*tensor)
        elif tensor is not None:
            total += tensor.numel() * tensor.element_size()
    return total


def bench_cuda(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    iters: int = 30,
    flush_l2_bytes: int = 256 * 1024 * 1024,
) -> float:
    if flush_l2_bytes > 0:
        flush_buffer = torch.empty(flush_l2_bytes // 4, device="cuda", dtype=torch.int32)
    else:
        flush_buffer = None

    torch.cuda.synchronize()
    for _ in range(warmup):
        if flush_buffer is not None:
            flush_buffer.zero_()
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        if flush_buffer is not None:
            flush_buffer.zero_()
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1e3


@dataclass(frozen=True)
class GroupPlan:
    total_m: int
    padded_total_m: int
    total_blocks: int
    grouped_layout: torch.Tensor
    block_to_group: torch.Tensor
    dense_to_padded: torch.Tensor
    ks_tensor: torch.Tensor
    starts_tensor: torch.Tensor
    actual_ms_tensor: torch.Tensor
    block_starts_tensor: torch.Tensor
    aligned_ms_host: tuple[int, ...] | None = None

    @property
    def num_groups(self) -> int:
        return int(self.ks_tensor.numel())

    @property
    def aligned_ms_list(self) -> list[int]:
        if self.aligned_ms_host is not None:
            return list(self.aligned_ms_host)
        return [int(v) for v in self.ks_tensor.tolist()]


def build_group_plan(offs: torch.Tensor, *, total_m: int | None = None) -> GroupPlan:
    assert offs.dim() == 1
    assert offs.dtype == torch.int32
    device = offs.device
    starts_tensor = torch.empty_like(offs)
    if offs.numel() > 0:
        starts_tensor[0] = 0
        if offs.numel() > 1:
            starts_tensor[1:] = offs[:-1]
    actual_ms_tensor = offs - starts_tensor
    aligned_ms_tensor = ((actual_ms_tensor + GROUP_ALIGNMENT - 1) // GROUP_ALIGNMENT) * GROUP_ALIGNMENT
    padded_ends = aligned_ms_tensor.cumsum(0)
    block_starts_tensor = (padded_ends - aligned_ms_tensor) // GROUP_ALIGNMENT
    ks_tensor = aligned_ms_tensor.contiguous()
    padded_total_m = int(padded_ends[-1].item()) if offs.numel() else 0
    total_blocks = padded_total_m // GROUP_ALIGNMENT
    grouped_layout = torch.empty((padded_total_m,), dtype=torch.int32, device=device)
    block_to_group = torch.empty((total_blocks,), dtype=torch.int32, device=device)
    dense_to_padded = torch.empty(
        ((total_m if total_m is not None else int(offs[-1].item())) if offs.numel() else 0,),
        dtype=torch.int32,
        device=device,
    )
    if offs.numel():
        _build_grouped_layout_triton(
            grouped_layout,
            block_to_group,
            dense_to_padded,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
        )
    return GroupPlan(
        total_m=(total_m if total_m is not None else int(offs[-1].item())) if offs.numel() else 0,
        padded_total_m=padded_total_m,
        total_blocks=total_blocks,
        grouped_layout=grouped_layout,
        block_to_group=block_to_group,
        dense_to_padded=dense_to_padded,
        ks_tensor=ks_tensor,
        starts_tensor=starts_tensor,
        actual_ms_tensor=actual_ms_tensor,
        block_starts_tensor=block_starts_tensor,
    )

def per_token_cast_to_fp8(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    padded_n = align(n, gran_k)
    x_padded = torch.empty((m, padded_n), dtype=x.dtype, device=x.device).fill_(0)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, -1, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(MIN_SCALE)
    sf = x_amax / FP8_MAX
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    return (
        (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, padded_n)[:, :n].contiguous(),
        sf,
    )


def per_channel_cast_to_fp8(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.size(0) % gran_k == 0
    m, n = x.shape
    x_view = x.view(-1, gran_k, n)
    x_amax = x_view.abs().float().amax(dim=1).view(-1, n).clamp(MIN_SCALE)
    sf = x_amax / FP8_MAX
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    return (x_view * (1.0 / sf.unsqueeze(1))).to(torch.float8_e4m3fn).view(m, n), sf


def per_block_cast_to_fp8(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros((align(m, gran_k), align(n, gran_k)), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, gran_k, x_padded.size(1) // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(MIN_SCALE)
    sf = x_amax / FP8_MAX
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(x_view.size(0), x_view.size(2))


def grouped_cast_fp8(
    x: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = GROUP_ALIGNMENT,
    use_block_cast_for_fp8: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_groups, mn, k = x.size()
    scales = (
        torch.empty(
            (num_groups, ceil_div(mn, gran_k), ceil_div(k, gran_k)),
            device=x.device,
            dtype=torch.float32,
        )
        if use_block_cast_for_fp8
        else torch.empty((num_groups, mn, ceil_div(k, gran_k)), device=x.device, dtype=torch.float32)
    )
    fp8 = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    for i in range(num_groups):
        fp8[i], scales[i] = (
            per_block_cast_to_fp8(x[i], use_ue8m0=use_ue8m0, gran_k=gran_k)
            if use_block_cast_for_fp8
            else per_token_cast_to_fp8(x[i], use_ue8m0=use_ue8m0, gran_k=gran_k)
        )
    return fp8, scales


def pack_rows_torch(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    out = torch.zeros((plan.padded_total_m, x.size(1)), device=x.device, dtype=x.dtype)
    for src_start, actual_m, block_start in zip(
        plan.starts_tensor.tolist(),
        plan.actual_ms_tensor.tolist(),
        plan.block_starts_tensor.tolist(),
    ):
        if actual_m:
            dst_start = block_start * GROUP_ALIGNMENT
            out[dst_start : dst_start + actual_m] = x[src_start : src_start + actual_m]
    return out


def unpack_rows_torch(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    out = x.new_empty((plan.total_m, x.size(1)))
    for dst_start, actual_m, block_start in zip(
        plan.starts_tensor.tolist(),
        plan.actual_ms_tensor.tolist(),
        plan.block_starts_tensor.tolist(),
    ):
        if actual_m:
            src_start = block_start * GROUP_ALIGNMENT
            out[dst_start : dst_start + actual_m] = x[src_start : src_start + actual_m]
    return out


if HAS_TRITON:

    @triton.jit
    def _build_grouped_layout_kernel(
        grouped_layout_ptr,
        block_to_group_ptr,
        dense_to_padded_ptr,
        starts_ptr,
        actual_ms_ptr,
        aligned_ms_ptr,
        block_starts_ptr,
        BLOCK_M: tl.constexpr,
    ):
        pid_g = tl.program_id(axis=0)
        start = tl.load(starts_ptr + pid_g)
        actual_m = tl.load(actual_ms_ptr + pid_g)
        aligned_m = tl.load(aligned_ms_ptr + pid_g)
        block_start = tl.load(block_starts_ptr + pid_g)
        dst_start = block_start * BLOCK_M
        block_idx = 0
        while block_idx < (aligned_m // BLOCK_M):
            row_offsets = block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            values = tl.where(row_offsets < actual_m, pid_g, -1)
            tl.store(grouped_layout_ptr + dst_start + row_offsets, values)
            tl.store(
                dense_to_padded_ptr + start + row_offsets,
                dst_start + row_offsets,
                mask=row_offsets < actual_m,
            )
            tl.store(block_to_group_ptr + block_start + block_idx, pid_g)
            block_idx += 1

    @triton.jit
    def _pack_rows_kernel(
        x_ptr,
        row_idx_ptr,
        out_ptr,
        total_rows,
        num_cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < total_rows
        col_mask = cols < num_cols
        dst_rows = tl.load(row_idx_ptr + rows, mask=row_mask, other=0)
        ptrs = x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xn
        vals = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        out_ptrs = out_ptr + dst_rows[:, None] * stride_ym + cols[None, :] * stride_yn
        tl.store(out_ptrs, vals, mask=row_mask[:, None] & col_mask[None, :])


    @triton.jit
    def _unpack_rows_kernel(
        x_ptr,
        row_idx_ptr,
        out_ptr,
        total_rows,
        num_cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < total_rows
        col_mask = cols < num_cols
        src_rows = tl.load(row_idx_ptr + rows, mask=row_mask, other=0)
        ptrs = x_ptr + src_rows[:, None] * stride_xm + cols[None, :] * stride_xn
        vals = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        out_ptrs = out_ptr + rows[:, None] * stride_ym + cols[None, :] * stride_yn
        tl.store(out_ptrs, vals, mask=row_mask[:, None] & col_mask[None, :])


    @triton.jit
    def _per_token_fp8_kernel(
        x_ptr,
        out_ptr,
        sf_ptr,
        rows,
        cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        stride_sm,
        stride_sk,
        USE_UE8M0: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_k = tl.program_id(axis=1)
        row_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (row_offsets[:, None] < rows) & (col_offsets[None, :] < cols)
        x = tl.load(
            x_ptr + row_offsets[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1e-4)
        if USE_UE8M0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        y = x / scale[:, None]
        tl.store(
            out_ptr + row_offsets[:, None] * stride_ym + col_offsets[None, :] * stride_yn,
            y.to(tl.float8e4nv),
            mask=mask,
        )
        tl.store(sf_ptr + row_offsets * stride_sm + pid_k * stride_sk, scale, mask=row_offsets < rows)


    @triton.jit
    def _per_channel_fp8_kernel(
        x_ptr,
        out_ptr,
        sf_ptr,
        rows,
        cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        stride_sm,
        stride_sn,
        USE_UE8M0: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_k = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        row_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row_offsets[:, None] < rows) & (col_offsets[None, :] < cols)
        x = tl.load(
            x_ptr + row_offsets[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-4)
        if USE_UE8M0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        y = x / scale[None, :]
        tl.store(
            out_ptr + row_offsets[:, None] * stride_ym + col_offsets[None, :] * stride_yn,
            y.to(tl.float8e4nv),
            mask=mask,
        )
        tl.store(sf_ptr + pid_k * stride_sm + col_offsets * stride_sn, scale, mask=col_offsets < cols)


    @triton.jit
    def _grouped_per_token_fp8_kernel(
        x_ptr,
        block_to_group_ptr,
        starts_ptr,
        actual_ms_ptr,
        block_starts_ptr,
        out_ptr,
        sf_ptr,
        cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        stride_sm,
        stride_sk,
        USE_UE8M0: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_BLOCK_M: tl.constexpr,
    ):
        pid_blk = tl.program_id(axis=0)
        pid_sub = tl.program_id(axis=1)
        pid_k = tl.program_id(axis=2)
        pid_g = tl.load(block_to_group_ptr + pid_blk)
        src_start = tl.load(starts_ptr + pid_g)
        actual_m = tl.load(actual_ms_ptr + pid_g)
        block_start = tl.load(block_starts_ptr + pid_g)
        local_block = pid_blk - block_start
        row_offsets = local_block * GROUP_BLOCK_M + pid_sub * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        valid_rows = row_offsets < actual_m
        valid_cols = col_offsets < cols
        src_rows = src_start + row_offsets
        dst_rows = pid_blk * GROUP_BLOCK_M + pid_sub * BLOCK_M + tl.arange(0, BLOCK_M)
        x = tl.load(
            x_ptr + src_rows[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=valid_rows[:, None] & valid_cols[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1e-4)
        if USE_UE8M0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        y = x / scale[:, None]
        tl.store(
            out_ptr + dst_rows[:, None] * stride_ym + col_offsets[None, :] * stride_yn,
            y.to(tl.float8e4nv),
            mask=valid_rows[:, None] & valid_cols[None, :],
        )
        tl.store(sf_ptr + dst_rows * stride_sm + pid_k * stride_sk, scale, mask=valid_rows)


    @triton.jit
    def _grouped_per_channel_fp8_sm90_kmajor_kernel(
        x_ptr,
        block_to_group_ptr,
        starts_ptr,
        actual_ms_ptr,
        aligned_ms_ptr,
        block_starts_ptr,
        out_ptr,
        sf_ptr,
        cols,
        stride_xm,
        stride_xn,
        stride_sf0,
        stride_sf1,
        USE_UE8M0: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_blk = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        pid_g = tl.load(block_to_group_ptr + pid_blk)
        src_start = tl.load(starts_ptr + pid_g)
        actual_m = tl.load(actual_ms_ptr + pid_g)
        aligned_m = tl.load(aligned_ms_ptr + pid_g)
        block_start = tl.load(block_starts_ptr + pid_g)
        local_block = pid_blk - block_start
        row_offsets = local_block * BLOCK_K + tl.arange(0, BLOCK_K)
        col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_rows = row_offsets < actual_m
        valid_cols = col_offsets < cols
        src_rows = src_start + row_offsets
        x = tl.load(
            x_ptr + src_rows[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=valid_rows[:, None] & valid_cols[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-4)
        if USE_UE8M0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        y = x / scale[None, :]
        flat_base = block_start * BLOCK_K * cols
        out_ptrs = out_ptr + flat_base + col_offsets[:, None] * aligned_m + row_offsets[None, :]
        tl.store(out_ptrs, tl.trans(y).to(tl.float8e4nv), mask=valid_cols[:, None] & (row_offsets[None, :] < aligned_m))
        tl.store(
            sf_ptr + pid_blk * stride_sf0 + col_offsets * stride_sf1,
            scale,
            mask=valid_cols,
        )


    @triton.jit
    def _grouped_per_block_fp8_kernel(
        x_ptr,
        out_ptr,
        sf_ptr,
        groups,
        rows,
        cols,
        stride_xg,
        stride_xm,
        stride_xn,
        stride_yg,
        stride_ym,
        stride_yn,
        stride_sg,
        stride_sm,
        stride_sn,
        USE_UE8M0: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_g = tl.program_id(axis=0)
        pid_m = tl.program_id(axis=1)
        pid_n = tl.program_id(axis=2)
        row_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (pid_g < groups) & (row_offsets[:, None] < rows) & (col_offsets[None, :] < cols)
        x = tl.load(
            x_ptr + pid_g * stride_xg + row_offsets[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax / 448.0, 1e-4)
        if USE_UE8M0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        y = x / scale
        tl.store(
            out_ptr + pid_g * stride_yg + row_offsets[:, None] * stride_ym + col_offsets[None, :] * stride_yn,
            y.to(tl.float8e4nv),
            mask=mask,
        )
        tl.store(sf_ptr + pid_g * stride_sg + pid_m * stride_sm + pid_n * stride_sn, scale, mask=pid_g < groups)


    @triton.jit
    def _unpack_grouped_rows_kernel(
        x_ptr,
        block_to_group_ptr,
        starts_ptr,
        actual_ms_ptr,
        block_starts_ptr,
        out_ptr,
        cols,
        stride_xm,
        stride_xn,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_BLOCK_M: tl.constexpr,
    ):
        pid_blk = tl.program_id(axis=0)
        pid_sub = tl.program_id(axis=1)
        pid_n = tl.program_id(axis=2)
        pid_g = tl.load(block_to_group_ptr + pid_blk)
        block_start = tl.load(block_starts_ptr + pid_g)
        dst_start = tl.load(starts_ptr + pid_g)
        actual_m = tl.load(actual_ms_ptr + pid_g)
        row_offsets = (pid_blk - block_start) * GROUP_BLOCK_M + pid_sub * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_rows = row_offsets < actual_m
        valid_cols = col_offsets < cols
        x = tl.load(
            x_ptr + (pid_blk * GROUP_BLOCK_M + pid_sub * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
            mask=valid_rows[:, None] & valid_cols[None, :],
            other=0.0,
        )
        tl.store(
            out_ptr + (dst_start + row_offsets)[:, None] * stride_ym + col_offsets[None, :] * stride_yn,
            x,
            mask=valid_rows[:, None] & valid_cols[None, :],
        )

    @triton.jit
    def _compact_rows_inplace_kernel(
        x_ptr,
        dense_to_padded_ptr,
        total_rows,
        cols,
        stride_xm,
        stride_xn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(axis=0)
        col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_cols = col_offsets < cols
        row_start = 0
        while row_start < total_rows:
            row_offsets = row_start + tl.arange(0, BLOCK_M)
            valid_rows = row_offsets < total_rows
            src_rows = tl.load(dense_to_padded_ptr + row_offsets, mask=valid_rows, other=0)
            x = tl.load(
                x_ptr + src_rows[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
                mask=valid_rows[:, None] & valid_cols[None, :],
                other=0.0,
            )
            tl.store(
                x_ptr + row_offsets[:, None] * stride_xm + col_offsets[None, :] * stride_xn,
                x,
                mask=valid_rows[:, None] & valid_cols[None, :],
            )
            row_start += BLOCK_M


def pack_rows_triton(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    assert HAS_TRITON
    return pack_rows_torch(x, plan)


def _build_grouped_layout_triton(
    grouped_layout: torch.Tensor,
    block_to_group: torch.Tensor,
    dense_to_padded: torch.Tensor,
    starts_tensor: torch.Tensor,
    actual_ms_tensor: torch.Tensor,
    aligned_ms_tensor: torch.Tensor,
    block_starts_tensor: torch.Tensor,
) -> None:
    assert HAS_TRITON
    _build_grouped_layout_kernel[(actual_ms_tensor.numel(),)](
        grouped_layout,
        block_to_group,
        dense_to_padded,
        starts_tensor,
        actual_ms_tensor,
        aligned_ms_tensor,
        block_starts_tensor,
        BLOCK_M=128,
        num_warps=4,
    )


def unpack_rows_triton(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    assert HAS_TRITON
    out = torch.empty((plan.total_m, x.size(1)), device=x.device, dtype=x.dtype)
    if plan.total_m == 0:
        return out
    grid = (plan.total_blocks, GROUP_ALIGNMENT // 32, ceil_div(x.size(1), 128))
    _unpack_grouped_rows_kernel[grid](
        x,
        plan.block_to_group,
        plan.starts_tensor,
        plan.actual_ms_tensor,
        plan.block_starts_tensor,
        out,
        x.size(1),
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=32,
        BLOCK_N=128,
        GROUP_BLOCK_M=GROUP_ALIGNMENT,
        num_warps=4,
    )
    return out


def compact_rows_inplace_triton(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    assert HAS_TRITON
    if plan.total_m == 0:
        return x.narrow(0, 0, 0)
    _compact_rows_inplace_kernel[(ceil_div(x.size(1), 128),)](
        x,
        plan.dense_to_padded,
        plan.total_m,
        x.size(1),
        x.stride(0),
        x.stride(1),
        BLOCK_M=64,
        BLOCK_N=128,
        num_warps=8,
    )
    return x.narrow(0, 0, plan.total_m)


def per_token_cast_to_fp8_triton(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 2
    assert gran_k == GROUP_ALIGNMENT
    rows, cols = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rows, ceil_div(cols, gran_k)), device=x.device, dtype=torch.float32)
    grid = lambda meta: (ceil_div(rows, meta["BLOCK_M"]), ceil_div(cols, meta["BLOCK_K"]))
    _per_token_fp8_kernel[grid](
        x,
        out,
        sf,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        sf.stride(0),
        sf.stride(1),
        USE_UE8M0=use_ue8m0,
        BLOCK_M=8,
        BLOCK_K=gran_k,
        num_warps=4,
    )
    return out, sf


def per_channel_cast_to_fp8_triton(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 2
    assert x.size(0) % gran_k == 0
    rows, cols = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sf = torch.empty((ceil_div(rows, gran_k), cols), device=x.device, dtype=torch.float32)
    grid = lambda meta: (ceil_div(rows, meta["BLOCK_K"]), ceil_div(cols, meta["BLOCK_N"]))
    _per_channel_fp8_kernel[grid](
        x,
        out,
        sf,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        sf.stride(0),
        sf.stride(1),
        USE_UE8M0=use_ue8m0,
        BLOCK_K=gran_k,
        BLOCK_N=128,
        num_warps=4,
    )
    return out, sf


def grouped_per_token_cast_to_fp8_triton(
    x: torch.Tensor, plan: GroupPlan, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 2
    assert gran_k == GROUP_ALIGNMENT
    out = torch.empty((plan.padded_total_m, x.size(1)), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(
        (plan.padded_total_m, ceil_div(x.size(1), gran_k)),
        device=x.device,
        dtype=torch.float32,
    )
    if plan.num_groups == 0:
        return out, sf
    grid = (plan.total_blocks, GROUP_ALIGNMENT // 8, ceil_div(x.size(1), gran_k))
    _grouped_per_token_fp8_kernel[grid](
        x,
        plan.block_to_group,
        plan.starts_tensor,
        plan.actual_ms_tensor,
        plan.block_starts_tensor,
        out,
        sf,
        x.size(1),
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        sf.stride(0),
        sf.stride(1),
        USE_UE8M0=use_ue8m0,
        BLOCK_M=8,
        BLOCK_K=gran_k,
        GROUP_BLOCK_M=GROUP_ALIGNMENT,
        num_warps=4,
    )
    return out, sf


def grouped_per_channel_cast_to_fp8_triton(
    x: torch.Tensor, plan: GroupPlan, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 2
    assert gran_k == GROUP_ALIGNMENT
    raise NotImplementedError("row-major grouped per-channel quantization is no longer used on SM90")


def grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
    x: torch.Tensor, plan: GroupPlan, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 2
    assert gran_k == GROUP_ALIGNMENT
    out = torch.empty((plan.padded_total_m * x.size(1),), device=x.device, dtype=torch.float8_e4m3fn)
    total_blocks = plan.padded_total_m // gran_k
    sf = torch.empty((total_blocks, x.size(1)), device=x.device, dtype=torch.float32)
    if plan.num_groups == 0:
        return out, sf.T
    grid = (plan.total_blocks, ceil_div(x.size(1), 128))
    _grouped_per_channel_fp8_sm90_kmajor_kernel[grid](
        x,
        plan.block_to_group,
        plan.starts_tensor,
        plan.actual_ms_tensor,
        plan.ks_tensor,
        plan.block_starts_tensor,
        out,
        sf,
        x.size(1),
        x.stride(0),
        x.stride(1),
        sf.stride(0),
        sf.stride(1),
        USE_UE8M0=use_ue8m0,
        BLOCK_K=gran_k,
        BLOCK_N=128,
        num_warps=4,
    )
    return out, sf.T


def grouped_per_block_cast_to_fp8_triton(
    x: torch.Tensor, use_ue8m0: bool, gran_k: int = GROUP_ALIGNMENT
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert HAS_TRITON
    assert x.dim() == 3
    assert gran_k == GROUP_ALIGNMENT
    groups, rows, cols = x.shape
    out = torch.empty((groups, rows, cols), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(
        (groups, ceil_div(rows, gran_k), ceil_div(cols, gran_k)),
        device=x.device,
        dtype=torch.float32,
    )
    grid = (groups, ceil_div(rows, gran_k), ceil_div(cols, gran_k))
    _grouped_per_block_fp8_kernel[grid](
        x,
        out,
        sf,
        groups,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        sf.stride(0),
        sf.stride(1),
        sf.stride(2),
        USE_UE8M0=use_ue8m0,
        BLOCK_M=gran_k,
        BLOCK_N=gran_k,
        num_warps=8,
    )
    return out, sf


def get_pack_impl(name: str) -> Callable[[torch.Tensor, GroupPlan], torch.Tensor]:
    if name == "triton":
        if not HAS_TRITON:
            raise RuntimeError("Triton is not available")
        return pack_rows_triton
    if name == "torch":
        return pack_rows_torch
    raise ValueError(f"Unknown pack implementation: {name}")


def get_unpack_impl(name: str) -> Callable[[torch.Tensor, GroupPlan], torch.Tensor]:
    if name == "triton":
        if not HAS_TRITON:
            raise RuntimeError("Triton is not available")
        return unpack_rows_triton
    if name == "torch":
        return unpack_rows_torch
    raise ValueError(f"Unknown unpack implementation: {name}")


def get_per_token_impl(name: str) -> Callable[[torch.Tensor, bool, int], Tuple[torch.Tensor, torch.Tensor]]:
    if name == "triton":
        if not HAS_TRITON:
            raise RuntimeError("Triton is not available")
        return per_token_cast_to_fp8_triton
    if name == "torch":
        return per_token_cast_to_fp8
    raise ValueError(f"Unknown quantization implementation: {name}")


def get_per_channel_impl(name: str) -> Callable[[torch.Tensor, bool, int], Tuple[torch.Tensor, torch.Tensor]]:
    if name == "triton":
        if not HAS_TRITON:
            raise RuntimeError("Triton is not available")
        return per_channel_cast_to_fp8_triton
    if name == "torch":
        return per_channel_cast_to_fp8
    raise ValueError(f"Unknown quantization implementation: {name}")
