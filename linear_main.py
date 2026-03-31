from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from linear_fp8 import fp8_blockwise_mm
from utils import bench_cuda, calc_diff, max_abs_diff, rmse


torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    in_features: int
    out_features: int
    seed: int

    def make_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(self.seed)
        x = torch.randn((self.tokens, self.in_features), device="cuda", dtype=torch.bfloat16) / math.sqrt(self.in_features)
        weight = torch.randn(
            (self.out_features, self.in_features),
            device="cuda",
            dtype=torch.bfloat16,
        ) / math.sqrt(self.in_features)
        return x, weight

    @property
    def flops(self) -> int:
        return 2 * self.tokens * self.in_features * self.out_features


def get_cases() -> list[Case]:
    tokens = (8_192, 16_384, 32_768)
    return [
        Case(f"glm5_dense_{t//1024}k", t, 6144, 6144, 100 + i)
        for i, t in enumerate(tokens)
    ] + [
        Case(f"glm5_mlp_up_{t//1024}k", t, 6144, 12288, 200 + i)
        for i, t in enumerate(tokens)
    ] + [
        Case(f"glm5_mlp_down_{t//1024}k", t, 12288, 6144, 300 + i)
        for i, t in enumerate(tokens)
    ]


def clone_with_grad(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x.detach().clone().requires_grad_(True), weight.detach().clone().requires_grad_(True)


def summarize_metric(name: str, ref: torch.Tensor, test: torch.Tensor) -> str:
    return (
        f"{name}: sim_diff={calc_diff(ref, test):.6f} "
        f"max_abs={max_abs_diff(ref, test):.6f} "
        f"rmse={rmse(ref, test):.6f}"
    )


def format_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def deepgemm_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return fp8_blockwise_mm.apply(x, weight, 128, torch.bfloat16)


def baseline_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight)


def run_correctness(case: Case) -> None:
    x, weight = case.make_tensors()
    ref_x, ref_w = clone_with_grad(x, weight)
    dg_x, dg_w = clone_with_grad(x, weight)

    ref_out = baseline_linear(ref_x, ref_w)
    dg_out = deepgemm_linear(dg_x, dg_w)
    grad_out = torch.randn_like(ref_out)

    ref_dx, ref_dw = torch.autograd.grad(ref_out, (ref_x, ref_w), grad_outputs=grad_out)
    dg_dx, dg_dw = torch.autograd.grad(dg_out, (dg_x, dg_w), grad_outputs=grad_out)

    print(f"[correctness] {case.name}")
    print(f"  dg  {summarize_metric('out', ref_out, dg_out)}")
    print(f"  dg  {summarize_metric('dX', ref_dx, dg_dx)}")
    print(f"  dg  {summarize_metric('dW', ref_dw, dg_dw)}")


def bench_forward(case: Case, implementation: str, warmup: int, iters: int) -> tuple[float, float]:
    x, weight = case.make_tensors()
    if implementation == "baseline":
        fn = lambda: baseline_linear(x, weight)
    else:
        fn = lambda: deepgemm_linear(x, weight)
    seconds = bench_cuda(fn, warmup=warmup, iters=iters)
    tflops = case.flops / seconds / 1e12
    return seconds, tflops


def bench_backward(case: Case, implementation: str, warmup: int, iters: int) -> tuple[float, float]:
    x, weight = case.make_tensors()
    x, weight = clone_with_grad(x, weight)
    if implementation == "baseline":
        out = baseline_linear(x, weight)
    else:
        out = deepgemm_linear(x, weight)
    grad_out = torch.randn_like(out)
    fn = lambda: torch.autograd.grad(out, (x, weight), grad_outputs=grad_out, retain_graph=True)
    seconds = bench_cuda(fn, warmup=warmup, iters=iters)
    tflops = case.flops / seconds / 1e12
    return seconds, tflops


def peak_forward_memory(case: Case, implementation: str) -> tuple[int, int]:
    x, weight = case.make_tensors()
    if implementation == "baseline":
        fn = lambda: baseline_linear(x, weight)
    else:
        fn = lambda: deepgemm_linear(x, weight)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() - base_allocated
    peak_reserved = torch.cuda.max_memory_reserved() - base_reserved
    del out, x, weight
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def peak_backward_memory(case: Case, implementation: str) -> tuple[int, int]:
    x, weight = case.make_tensors()
    x, weight = clone_with_grad(x, weight)
    if implementation == "baseline":
        out = baseline_linear(x, weight)
    else:
        out = deepgemm_linear(x, weight)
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
    del grads, grad_out, out, x, weight
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def run_bench(case: Case, warmup: int, iters: int) -> None:
    base_forward_seconds, base_forward_tflops = bench_forward(case, "baseline", warmup, iters)
    dg_forward_seconds, dg_forward_tflops = bench_forward(case, "deepgemm", warmup, iters)

    base_backward_seconds, base_backward_tflops = bench_backward(case, "baseline", warmup, iters)
    dg_backward_seconds, dg_backward_tflops = bench_backward(case, "deepgemm", warmup, iters)

    base_forward_mem = peak_forward_memory(case, "baseline")
    dg_forward_mem = peak_forward_memory(case, "deepgemm")

    base_backward_mem = peak_backward_memory(case, "baseline")
    dg_backward_mem = peak_backward_memory(case, "deepgemm")

    print(f"[bench] {case.name}")
    print(
        f"  forward: baseline {base_forward_seconds * 1e6:.1f} us / {base_forward_tflops:.2f} TFLOPS | "
        f"deepgemm {dg_forward_seconds * 1e6:.1f} us / {dg_forward_tflops:.2f} TFLOPS ({base_forward_seconds / dg_forward_seconds:.2f}x baseline)"
    )
    print(
        f"  backward: baseline {base_backward_seconds * 1e6:.1f} us / {base_backward_tflops:.2f} TFLOPS | "
        f"deepgemm {dg_backward_seconds * 1e6:.1f} us / {dg_backward_tflops:.2f} TFLOPS ({base_backward_seconds / dg_backward_seconds:.2f}x baseline)"
    )
    print(
        f"  peak fwd memory: baseline {format_gib(base_forward_mem[0])} alloc / {format_gib(base_forward_mem[1])} reserved | "
        f"deepgemm {format_gib(dg_forward_mem[0])} alloc / {format_gib(dg_forward_mem[1])} reserved"
    )
    print(
        f"  peak bwd memory: baseline {format_gib(base_backward_mem[0])} alloc / {format_gib(base_backward_mem[1])} reserved | "
        f"deepgemm {format_gib(dg_backward_mem[0])} alloc / {format_gib(dg_backward_mem[1])} reserved"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("correctness", "bench", "all"), default="all")
    parser.add_argument("--case", default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = get_cases()
    if args.case != "all":
        cases = [case for case in cases if case.name == args.case]
    if args.mode in ("correctness", "all"):
        for case in cases:
            run_correctness(case)
    if args.mode in ("bench", "all"):
        for case in cases:
            run_bench(case, args.warmup, args.iters)


if __name__ == "__main__":
    main()
