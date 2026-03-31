from __future__ import annotations

import torch
from torch import nn

import deep_gemm

from utils import GROUP_ALIGNMENT, per_block_cast_to_fp8_triton, per_token_cast_to_fp8_triton


class fp8_blockwise_mm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, block_size, out_dtype=torch.bfloat16):
        assert block_size == GROUP_ALIGNMENT
        assert x.dtype == torch.bfloat16
        assert weight.dtype == torch.bfloat16
        assert x.is_cuda and weight.is_cuda
        assert x.shape[-1] == weight.shape[1]
        assert out_dtype == torch.bfloat16
        assert torch.cuda.get_device_capability(torch.cuda.current_device())[0] == 9
        assert deep_gemm.get_mk_alignment_for_contiguous_layout() == GROUP_ALIGNMENT

        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        x_fp8 = per_token_cast_to_fp8_triton(x_2d, False, block_size)
        weight_fp8 = per_block_cast_to_fp8_triton(weight, False, block_size)

        out = torch.empty((x_2d.size(0), weight.size(0)), device=x.device, dtype=out_dtype)
        deep_gemm.fp8_gemm_nt(x_fp8, weight_fp8, out)

        ctx.save_for_backward(x_2d, weight)
        ctx.x_shape = x_shape
        ctx.block_size = block_size
        return out.reshape(*x_shape[:-1], out.size(-1))

    @staticmethod
    def backward(ctx, grad_output):
        x_2d, weight = ctx.saved_tensors
        block_size = ctx.block_size
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()

        grad_x = grad_weight = None

        if ctx.needs_input_grad[0]:
            grad_output_fp8 = per_token_cast_to_fp8_triton(grad_output_2d, False, block_size)
            weight_t = weight.transpose(0, 1).contiguous()
            weight_dx_fp8 = per_block_cast_to_fp8_triton(weight_t, False, block_size)
            grad_x_2d = torch.empty_like(x_2d)
            deep_gemm.fp8_gemm_nt(grad_output_fp8, weight_dx_fp8, grad_x_2d)
            grad_x = grad_x_2d.reshape(ctx.x_shape)

        if ctx.needs_input_grad[1]:
            grad_output_t = grad_output_2d.transpose(0, 1).contiguous()
            x_t = x_2d.transpose(0, 1).contiguous()
            grad_output_t_fp8 = per_token_cast_to_fp8_triton(grad_output_t, False, block_size)
            # TorchAO's dW RHS path uses (block_size x 1) activation groups on x in its
            # original [M, K] layout. DeepGEMM consumes the same operand as x.T in NT form,
            # so the equivalent layout here is row-wise 1 x block_size quantization on x.T.
            x_t_fp8 = per_token_cast_to_fp8_triton(x_t, False, block_size)
            grad_weight_fp32 = torch.zeros_like(weight, dtype=torch.float32)
            deep_gemm.fp8_gemm_nt(
                grad_output_t_fp8,
                x_t_fp8,
                grad_weight_fp32,
                c=grad_weight_fp32,
                recipe=(1, 1, 128),
            )
            grad_weight = grad_weight_fp32.to(weight.dtype)

        return grad_x, grad_weight, None, None


class Float8BlockwiseLinear(nn.Linear):
    supported_dtypes = [torch.bfloat16]

    def __init__(self, *args, block_size: int = 128, dtype=torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        assert dtype in self.supported_dtypes
        assert block_size == GROUP_ALIGNMENT
        assert self.bias is None
        assert self.in_features % block_size == 0
        assert self.out_features % block_size == 0
        self.block_size = block_size
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_blockwise_mm.apply(x, self.weight, self.block_size, self.dtype)

    @classmethod
    def from_float(cls, mod):
        assert mod.bias is None
        assert mod.in_features % GROUP_ALIGNMENT == 0
        assert mod.out_features % GROUP_ALIGNMENT == 0
        with torch.device("meta"):
            new_mod = cls(
                mod.in_features,
                mod.out_features,
                bias=False,
            )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


class Float8BlockwiseLinearConfig:
    pass
