from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

import deep_gemm

from utils import (
    GROUP_ALIGNMENT,
    GroupPlan,
    build_group_plan,
    compact_rows_inplace_triton,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
)


Implementation = Literal["triton"]


@dataclass(frozen=True)
class KernelConfig:
    implementation: Implementation = "triton"
    granularity: int = GROUP_ALIGNMENT


def _arch_major() -> int:
    return torch.cuda.get_device_capability(torch.cuda.current_device())[0]


def _validate_sm90() -> None:
    if _arch_major() != 9:
        raise RuntimeError("this implementation now targets SM90 only")


def _validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
) -> None:
    if x.dim() != 2:
        raise ValueError(f"expected `input` to be rank-2, got shape={tuple(x.shape)}")
    if weight.dim() != 3:
        raise ValueError(
            f"expected `mat2` to be rank-3, got shape={tuple(weight.shape)}"
        )
    if offs.dim() != 1 or offs.dtype != torch.int32:
        raise ValueError(
            "expected `offs` to be an int32 1D tensor of cumulative expert ends"
        )
    if bias is not None:
        raise RuntimeError("Bias not supported yet")
    if out_dtype is not None and out_dtype != x.dtype:
        raise RuntimeError("Grouped gemm output dtype must match `mat_a` dtype")
    if x.device.type != "cuda" or weight.device != x.device or offs.device != x.device:
        raise ValueError("all tensors must live on the same CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(
            "this operator currently supports bfloat16 inputs and weights only"
        )
    if offs.numel() != weight.size(0):
        raise ValueError("`offs` length must match the number of groups in `mat2`")
    if int(offs[-1].item()) != x.size(0):
        raise ValueError("the last offset must equal `input.size(0)`")
    if weight.size(1) != x.size(1):
        raise ValueError("contraction dimension mismatch between `input` and `mat2`")


def _unpack_output(x: torch.Tensor, plan: GroupPlan) -> torch.Tensor:
    return compact_rows_inplace_triton(x, plan)


def _quantize_tokens(
    x: torch.Tensor,
    *,
    plan: GroupPlan | None = None,
    implementation: Implementation,
    granularity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert implementation == "triton" and plan is not None
    return grouped_per_token_cast_to_fp8_triton(x, plan, False, granularity)


def _quantize_channels(
    x: torch.Tensor,
    *,
    plan: GroupPlan | None = None,
    implementation: Implementation,
    granularity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert implementation == "triton" and plan is not None
    return grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
        x, plan, False, granularity
    )


def _quantize_forward_weight(
    weight_kn: torch.Tensor, granularity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return grouped_per_block_cast_to_fp8_triton(
        weight_kn.transpose(1, 2), False, granularity
    )


def _quantize_dx_weight(
    weight_kn: torch.Tensor, granularity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return grouped_per_block_cast_to_fp8_triton(weight_kn, False, granularity)


def _wgrad(
    x: torch.Tensor,
    dy: torch.Tensor,
    plan: GroupPlan,
    config: KernelConfig,
    weight_shape: torch.Size,
) -> torch.Tensor:
    num_groups, k, n = weight_shape
    x_k_major = _quantize_channels(
        x,
        plan=plan,
        implementation=config.implementation,
        granularity=config.granularity,
    )
    dy_k_major = _quantize_channels(
        dy,
        plan=plan,
        implementation=config.implementation,
        granularity=config.granularity,
    )
    grad_weight = torch.zeros((num_groups, k, n), device=x.device, dtype=torch.float32)
    deep_gemm.k_grouped_fp8_gemm_nt_contiguous(
        x_k_major,
        dy_k_major,
        grad_weight,
        plan.aligned_ms_list,
        plan.ks_tensor,
        grad_weight,
    )
    return grad_weight.to(torch.bfloat16)


class GroupedFP8GemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor,
        bias: Optional[torch.Tensor],
        out_dtype: Optional[torch.dtype],
        implementation: str,
    ) -> torch.Tensor:
        _validate_inputs(x, weight, offs, bias, out_dtype)
        _validate_sm90()
        if implementation != "triton":
            raise RuntimeError("only the Triton quantization path is supported")
        if deep_gemm.get_mk_alignment_for_contiguous_layout() != GROUP_ALIGNMENT:
            raise RuntimeError(
                "this implementation assumes DeepGEMM contiguous alignment of 128"
            )

        config = KernelConfig(implementation=implementation)  # type: ignore[arg-type]
        plan = build_group_plan(offs, total_m=x.size(0))
        x_fp8 = _quantize_tokens(
            x,
            plan=plan,
            implementation=config.implementation,
            granularity=config.granularity,
        )
        weight_fp8 = _quantize_forward_weight(weight, config.granularity)

        out_padded = torch.empty(
            (plan.padded_total_m, weight.size(2)), device=x.device, dtype=x.dtype
        )
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            x_fp8,
            weight_fp8,
            out_padded,
            plan.grouped_layout,
            use_psum_layout=False,
        )
        out = _unpack_output(out_padded, plan)

        ctx.plan = plan
        ctx.config = config
        ctx.save_for_backward(x, weight)
        return out if out_dtype is None else out.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        plan: GroupPlan = ctx.plan
        config: KernelConfig = ctx.config

        grad_x = grad_weight = None
        grad_output = grad_output.contiguous()

        if ctx.needs_input_grad[1]:
            grad_weight = _wgrad(x, grad_output, plan, config, weight.shape)

        if ctx.needs_input_grad[0]:
            dy_fp8 = _quantize_tokens(
                grad_output,
                plan=plan,
                implementation=config.implementation,
                granularity=config.granularity,
            )
            weight_dx_fp8 = _quantize_dx_weight(weight, config.granularity)
            grad_x_padded = torch.empty(
                (plan.padded_total_m, weight.size(1)),
                device=grad_output.device,
                dtype=grad_output.dtype,
            )
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                dy_fp8,
                weight_dx_fp8,
                grad_x_padded,
                plan.grouped_layout,
                use_psum_layout=False,
            )
            grad_x = _unpack_output(grad_x_padded, plan)

        return grad_x, grad_weight, None, None, None, None


def grouped_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    *,
    implementation: Implementation = "triton",
) -> torch.Tensor:
    return GroupedFP8GemmFunction.apply(
        x, weight, offs, bias, out_dtype, implementation
    )
