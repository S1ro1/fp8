from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Iterable

import torch

from grouped_fp8 import grouped_fp8_gemm
from utils import (
    GROUP_ALIGNMENT,
    bench_cuda,
    build_grouped_layout,
    calc_diff,
    count_bytes,
    grouped_per_block_cast_to_fp8_triton,
    grouped_per_channel_cast_to_fp8_sm90_kmajor_triton,
    grouped_per_token_cast_to_fp8_triton,
    max_abs_diff,
    rmse,
)


torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)


@dataclass(frozen=True)
class Case:
    name: str
    num_groups: int
    k: int
    n: int
    avg_tokens_per_group: int
    seed: int

    def actual_ms(self) -> tuple[int, ...]:
        rng = random.Random(self.seed)
        values = []
        for _ in range(self.num_groups):
            scale = 0.55 + 0.9 * rng.random()
            values.append(max(1, int(self.avg_tokens_per_group * scale)))
        return tuple(values)

    def offs(self) -> torch.Tensor:
        total = 0
        ends = []
        for m in self.actual_ms():
            total += m
            ends.append(total)
        return torch.tensor(ends, device="cuda", dtype=torch.int32)

    def make_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(self.seed)
        offs = self.offs()
        x = torch.randn(
            (int(offs[-1].item()), self.k), device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            (self.num_groups, self.k, self.n), device="cuda", dtype=torch.bfloat16
        )
        return x, weight, offs

    @property
    def total_m(self) -> int:
        return sum(self.actual_ms())

    @property
    def flops(self) -> int:
        return 2 * self.total_m * self.k * self.n


def get_cases() -> list[Case]:
    mixtral_routed_tokens = 32_768 * 4
    glm5_routed_tokens = 32_768 * 8
    glm5_local_groups = 32
    return [
        Case(
            "mixtral_ffn_up_32k_top4",
            num_groups=8,
            k=4096,
            n=14336,
            avg_tokens_per_group=mixtral_routed_tokens // 8,
            seed=1,
        ),
        Case(
            "mixtral_ffn_down_32k_top4",
            num_groups=8,
            k=14336,
            n=4096,
            avg_tokens_per_group=mixtral_routed_tokens // 8,
            seed=2,
        ),
        Case(
            "glm5_ffn_up_32k_top8_local32",
            num_groups=glm5_local_groups,
            k=6144,
            n=2048,
            avg_tokens_per_group=glm5_routed_tokens // glm5_local_groups,
            seed=3,
        ),
        Case(
            "glm5_ffn_down_32k_top8_local32",
            num_groups=glm5_local_groups,
            k=2048,
            n=6144,
            avg_tokens_per_group=glm5_routed_tokens // glm5_local_groups,
            seed=4,
        ),
    ]


def clone_with_grad(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.detach().clone().requires_grad_(
        True
    ), weight.detach().clone().requires_grad_(True)


def summarize_metric(name: str, ref: torch.Tensor, test: torch.Tensor) -> str:
    return (
        f"{name}: sim_diff={calc_diff(ref, test):.6f} "
        f"max_abs={max_abs_diff(ref, test):.6f} "
        f"rmse={rmse(ref, test):.6f}"
    )


def format_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def run_correctness(case: Case) -> dict[str, float]:
    x, weight, offs = case.make_tensors()
    ref_x, ref_w = clone_with_grad(x, weight)
    test_x, test_w = clone_with_grad(x, weight)

    ref_out = torch._grouped_mm(ref_x, ref_w, offs)
    test_out = grouped_fp8_gemm(test_x, test_w, offs)
    grad_out = torch.randn_like(ref_out)

    ref_dx, ref_dw = torch.autograd.grad(ref_out, (ref_x, ref_w), grad_outputs=grad_out)
    test_dx, test_dw = torch.autograd.grad(
        test_out, (test_x, test_w), grad_outputs=grad_out
    )

    metrics = {
        "out_sim_diff": calc_diff(ref_out, test_out),
        "out_max_abs": max_abs_diff(ref_out, test_out),
        "dx_sim_diff": calc_diff(ref_dx, test_dx),
        "dx_max_abs": max_abs_diff(ref_dx, test_dx),
        "dw_sim_diff": calc_diff(ref_dw, test_dw),
        "dw_max_abs": max_abs_diff(ref_dw, test_dw),
    }

    print(f"[correctness] {case.name} impl=triton")
    print(f"  {summarize_metric('out', ref_out, test_out)}")
    print(f"  {summarize_metric('dX', ref_dx, test_dx)}")
    print(f"  {summarize_metric('dW', ref_dw, test_dw)}")
    return metrics


def bench_forward(
    case: Case, implementation: str, warmup: int, iters: int
) -> tuple[float, float]:
    x, weight, offs = case.make_tensors()
    if implementation == "baseline":
        def fn() -> torch.Tensor:
            return torch._grouped_mm(x, weight, offs)
    else:
        def fn() -> torch.Tensor:
            return grouped_fp8_gemm(x, weight, offs)
    seconds = bench_cuda(fn, warmup=warmup, iters=iters)
    tflops = case.flops / seconds / 1e12
    return seconds, tflops


def bench_backward(
    case: Case, implementation: str, warmup: int, iters: int
) -> tuple[float, float]:
    x, weight, offs = case.make_tensors()
    x, weight = clone_with_grad(x, weight)
    if implementation == "baseline":
        out = torch._grouped_mm(x, weight, offs)
    else:
        out = grouped_fp8_gemm(x, weight, offs)
    grad_out = torch.randn_like(out)
    def fn() -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(out, (x, weight), grad_outputs=grad_out, retain_graph=True)
    seconds = bench_cuda(fn, warmup=warmup, iters=iters)
    tflops = case.flops / seconds / 1e12
    return seconds, tflops


def peak_forward_memory(case: Case, implementation: str) -> tuple[int, int]:
    x, weight, offs = case.make_tensors()
    if implementation == "baseline":
        def fn() -> torch.Tensor:
            return torch._grouped_mm(x, weight, offs)
    else:
        def fn() -> torch.Tensor:
            return grouped_fp8_gemm(x, weight, offs)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() - base_allocated
    peak_reserved = torch.cuda.max_memory_reserved() - base_reserved
    del out, x, weight, offs
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def peak_backward_memory(case: Case, implementation: str) -> tuple[int, int]:
    x, weight, offs = case.make_tensors()
    x, weight = clone_with_grad(x, weight)
    if implementation == "baseline":
        out = torch._grouped_mm(x, weight, offs)
    else:
        out = grouped_fp8_gemm(x, weight, offs)
    grad_out = torch.randn_like(out)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    grads = torch.autograd.grad(out, (x, weight), grad_outputs=grad_out)
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() - base_allocated
    peak_reserved = torch.cuda.max_memory_reserved() - base_reserved
    del grads, grad_out, out, x, weight, offs
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def run_preprocess_microbench(case: Case, warmup: int, iters: int) -> None:
    x, weight, offs = case.make_tensors()
    plan_seconds = bench_cuda(
        lambda: build_grouped_layout(offs, total_m=x.size(0)),
        warmup=warmup,
        iters=iters,
    )
    (
        _total_m,
        padded_total_m,
        _grouped_layout,
        block_to_group,
        ks_tensor,
        starts_tensor,
        actual_ms_tensor,
        block_starts_tensor,
    ) = build_grouped_layout(offs, total_m=x.size(0))
    token_seconds = bench_cuda(
        lambda: grouped_per_token_cast_to_fp8_triton(
            x,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            block_starts_tensor,
            False,
            GROUP_ALIGNMENT,
        ),
        warmup=warmup,
        iters=iters,
    )
    channel_seconds = bench_cuda(
        lambda: grouped_per_channel_cast_to_fp8_sm90_kmajor_triton(
            x,
            padded_total_m,
            block_to_group,
            starts_tensor,
            actual_ms_tensor,
            ks_tensor,
            block_starts_tensor,
            False,
            GROUP_ALIGNMENT,
        ),
        warmup=warmup,
        iters=iters,
    )
    weight_forward_seconds = bench_cuda(
        lambda: grouped_per_block_cast_to_fp8_triton(
            weight.transpose(1, 2), False, GROUP_ALIGNMENT
        ),
        warmup=warmup,
        iters=iters,
    )
    print(f"[preprocess] {case.name} impl=triton")
    print(f"  build_grouped_layout:{plan_seconds * 1e6:.1f} us")
    print(
        f"  grouped token-quant:  {token_seconds * 1e6:.1f} us "
        f"| {count_bytes(x) / token_seconds / 1e9:.1f} GB/s"
    )
    print(
        f"  grouped dW quant:    {channel_seconds * 1e6:.1f} us "
        f"| {count_bytes(x) / channel_seconds / 1e9:.1f} GB/s"
    )
    print(
        f"  grouped W block-quant:{weight_forward_seconds * 1e6:.1f} us "
        f"| {count_bytes(weight) / weight_forward_seconds / 1e9:.1f} GB/s"
    )


def select_cases(case_name: str) -> list[Case]:
    cases = get_cases()
    if case_name == "all":
        return cases
    selected = [case for case in cases if case.name == case_name]
    if not selected:
        raise ValueError(f"unknown case: {case_name}")
    return selected


def run_benchmarks(cases: Iterable[Case], warmup: int, iters: int) -> None:
    for case in cases:
        print(
            f"[shape] {case.name} groups={case.num_groups} m={case.total_m} k={case.k} n={case.n}"
        )
        base_forward_s, base_forward_tflops = bench_forward(
            case, "baseline", warmup, iters
        )
        base_backward_s, base_backward_tflops = bench_backward(
            case, "baseline", warmup, iters
        )
        base_forward_mem = peak_forward_memory(case, "baseline")
        base_backward_mem = peak_backward_memory(case, "baseline")
        print(
            f"  baseline forward:  {base_forward_s * 1e6:.1f} us | {base_forward_tflops:.1f} TFLOP/s"
        )
        print(
            f"  baseline backward: {base_backward_s * 1e6:.1f} us | {base_backward_tflops:.1f} TFLOP/s"
        )
        forward_s, forward_tflops = bench_forward(case, "triton", warmup, iters)
        backward_s, backward_tflops = bench_backward(case, "triton", warmup, iters)
        forward_mem = peak_forward_memory(case, "triton")
        backward_mem = peak_backward_memory(case, "triton")
        print(
            f"   triton forward:  {forward_s * 1e6:.1f} us | {forward_tflops:.1f} TFLOP/s | "
            f"{base_forward_s / forward_s:.2f}x baseline"
        )
        print(
            f"   triton backward: {backward_s * 1e6:.1f} us | {backward_tflops:.1f} TFLOP/s | "
            f"{base_backward_s / backward_s:.2f}x baseline"
        )
        print(
            f"   triton f+b:      {(forward_s + backward_s) * 1e6:.1f} us | "
            f"{(base_forward_s + base_backward_s) / (forward_s + backward_s):.2f}x baseline"
        )
        print(
            f"  peak fwd memory:  baseline {format_gib(base_forward_mem[0])} alloc / {format_gib(base_forward_mem[1])} reserved | "
            f"triton {format_gib(forward_mem[0])} alloc / {format_gib(forward_mem[1])} reserved"
        )
        print(
            f"  peak bwd memory:  baseline {format_gib(base_backward_mem[0])} alloc / {format_gib(base_backward_mem[1])} reserved | "
            f"triton {format_gib(backward_mem[0])} alloc / {format_gib(backward_mem[1])} reserved"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("correctness", "bench", "preprocess", "all"), default="all"
    )
    parser.add_argument("--case", default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"device={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()} "
        "triton=True"
    )
    print("target=sm90")

    cases = select_cases(args.case)

    if args.mode in ("correctness", "all"):
        for case in cases:
            run_correctness(case)

    if args.mode in ("preprocess", "all"):
        for case in cases[:1]:
            run_preprocess_microbench(case, args.warmup, args.iters)

    if args.mode in ("bench", "all"):
        run_benchmarks(cases, args.warmup, args.iters)


if __name__ == "__main__":
    main()
