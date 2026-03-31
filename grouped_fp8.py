from __future__ import annotations

from typing import Optional

import torch

import deep_gemm

from utils import (
    GROUP_ALIGNMENT,
    build_grouped_layout,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
    unpack_rows_triton,
)


def _validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
) -> None:
    if x.dim() != 2 or weight.dim() != 3:
        raise ValueError("expected input=(M, K), weight=(G, K, N)")
    if offs.dim() != 1 or offs.dtype != torch.int32:
        raise ValueError("expected offs to be a 1D int32 tensor")
    if x.device.type != "cuda" or weight.device != x.device or offs.device != x.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("only bfloat16 inputs and weights are supported")
    if weight.size(0) != offs.numel() or weight.size(1) != x.size(1):
        raise ValueError("group count or contraction dimension mismatch")
    if offs.numel() and int(offs[-1].item()) != x.size(0):
        raise ValueError("the last offset must equal input.size(0)")
    if bias is not None:
        raise RuntimeError("bias is not supported")
    if out_dtype is not None and out_dtype != x.dtype:
        raise RuntimeError("out_dtype must match input dtype")


def _compute_grad_weight(
    x: torch.Tensor,
    grad_output: torch.Tensor,
    weight_shape: torch.Size,
    padded_total_m: int,
    block_to_group: torch.Tensor,
    ks_tensor: torch.Tensor,
    starts_tensor: torch.Tensor,
    actual_ms_tensor: torch.Tensor,
    block_starts_tensor: torch.Tensor,
    aligned_ms: list[int],
) -> torch.Tensor:
    x_k_major = grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
        x,
        padded_total_m,
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        ks_tensor,
        block_starts_tensor,
        False,
        GROUP_ALIGNMENT,
    )
    dy_k_major = grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
        grad_output,
        padded_total_m,
        block_to_group,
        starts_tensor,
        actual_ms_tensor,
        ks_tensor,
        block_starts_tensor,
        False,
        GROUP_ALIGNMENT,
    )
    grad_weight = torch.zeros(weight_shape, device=x.device, dtype=torch.float32)
    deep_gemm.k_grouped_fp8_gemm_nt_contiguous(
        x_k_major,
        dy_k_major,
        grad_weight,
        aligned_ms,
        ks_tensor,
        grad_weight,
    )
    return grad_weight.to(torch.bfloat16)


class GroupedFP8Gemm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor,
        bias: Optional[torch.Tensor],
        out_dtype: Optional[torch.dtype],
    ) -> torch.Tensor:
        _validate_inputs(x, weight, offs, bias, out_dtype)
        if torch.cuda.get_device_capability(torch.cuda.current_device())[0] != 9:
            raise RuntimeError("this operator targets SM90 only")
        if deep_gemm.get_mk_alignment_for_contiguous_layout() != GROUP_ALIGNMENT:
            raise RuntimeError("expected DeepGEMM contiguous alignment of 128")

        (
            total_m,
            padded_total_m,
            grouped_layout,
            block_to_group,
            ks_tensor,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
        ) = build_grouped_layout(offs, total_m=x.size(0))

        x_fp8 = grouped_per_token_cast_to_fp8_triton(
            x,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
            False,
            GROUP_ALIGNMENT,
        )
        weight_fp8 = grouped_per_block_cast_to_fp8_triton(
            weight.transpose(1, 2),
            False,
            GROUP_ALIGNMENT,
        )

        out_padded = torch.empty(
            (padded_total_m, weight.size(2)),
            device=x.device,
            dtype=x.dtype,
        )
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            x_fp8,
            weight_fp8,
            out_padded,
            grouped_layout,
            use_psum_layout=False,
        )
        out = unpack_rows_triton(
            out_padded,
            total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
        )

        ctx.padded_total_m = padded_total_m
        ctx.aligned_ms = ks_tensor.tolist()
        ctx.save_for_backward(
            x,
            weight,
            grouped_layout,
            block_to_group,
            ks_tensor,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
        )
        return out if out_dtype is None else out.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (
            x,
            weight,
            grouped_layout,
            block_to_group,
            ks_tensor,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
        ) = ctx.saved_tensors
        padded_total_m = ctx.padded_total_m
        aligned_ms = ctx.aligned_ms
        grad_output = grad_output.contiguous()

        grad_x = grad_weight = None

        if ctx.needs_input_grad[1]:
            grad_weight = _compute_grad_weight(
                x,
                grad_output,
                weight.shape,
                padded_total_m,
                block_to_group,
                ks_tensor,
                starts_tensor,
                actual_ms_tensor,
                block_starts_tensor,
                aligned_ms,
            )

        if ctx.needs_input_grad[0]:
            dy_fp8 = grouped_per_token_cast_to_fp8_triton(
                grad_output,
                padded_total_m,
                block_to_group,
                starts_tensor,
                actual_ms_tensor,
                block_starts_tensor,
                False,
                GROUP_ALIGNMENT,
            )
            weight_dx_fp8 = grouped_per_block_cast_to_fp8_triton(
                weight,
                False,
                GROUP_ALIGNMENT,
            )
            grad_x_padded = torch.empty(
                (padded_total_m, weight.size(1)),
                device=grad_output.device,
                dtype=grad_output.dtype,
            )
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                dy_fp8,
                weight_dx_fp8,
                grad_x_padded,
                grouped_layout,
                use_psum_layout=False,
            )
            grad_x = unpack_rows_triton(
                grad_x_padded,
                x.size(0),
                block_to_group,
                starts_tensor,
                actual_ms_tensor,
                block_starts_tensor,
            )

        return grad_x, grad_weight, None, None, None


def grouped_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    return GroupedFP8Gemm.apply(x, weight, offs, bias, out_dtype)
