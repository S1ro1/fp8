# DeepGEMM FP8 Grouped GEMM Playground

This repository benchmarks a DeepGEMM-based FP8 drop-in replacement for `torch._grouped_mm` on SM90/H200 and includes a custom autograd operator with:

- FP8 grouped forward via `deep_gemm.m_grouped_fp8_gemm_nt_contiguous`
- FP8 grouped data-grad via the same M-grouped kernel
- FP8 grouped weight-grad via DeepGEMM K-grouped kernels

The public entrypoint is [`main.py`](/home/matej/dev/deep-gemm-fp8-playground/main.py).
The linear benchmark entrypoint is [`linear_main.py`](/home/matej/dev/deep-gemm-fp8-playground/linear_main.py).

## Run

Use the H200 node, not the local workstation:

```bash
ssh ltc-idc3-hgx8-h200-126
cd /home/matej/dev/deep-gemm-fp8-playground
. .venv/bin/activate
python main.py --mode all --warmup 10 --iters 20
```

For the standalone linear benchmark:

```bash
cd /home/matej/dev/deep-gemm-fp8-playground
. .venv/bin/activate
python linear_main.py --mode all --warmup 2 --iters 5
```

## Modes

- `--mode correctness`: compare forward, `dX`, and `dW` against `torch._grouped_mm`
- `--mode preprocess`: benchmark `build_grouped_layout` and the Triton direct quantization kernels
- `--mode bench`: benchmark forward, backward, and combined forward+backward throughput
- `--mode all`: run everything

## Default Shapes

- `mixtral_ffn_up_32k_top4`: 8 experts, `K=4096`, `N=14336`, routed tokens `32_768 * 4`
- `mixtral_ffn_down_32k_top4`: 8 experts, `K=14336`, `N=4096`, routed tokens `32_768 * 4`

Linear:

- `glm5_dense_{8k,16k,32k}`: `K=6144`, `N=6144`
- `glm5_mlp_up_{8k,16k,32k}`: `K=6144`, `N=12288`
- `glm5_mlp_down_{8k,16k,32k}`: `K=12288`, `N=6144`

## Latest H200 Run

Validated on `ltc-idc3-hgx8-h200-126` with:

```bash
python main.py --mode all --warmup 2 --iters 3
```

- `mixtral_ffn_up_32k_top4`: forward `1.51x`, backward `1.12x`, combined `1.22x` vs native BF16
- `mixtral_ffn_down_32k_top4`: forward `1.58x`, backward `1.15x`, combined `1.26x` vs native BF16
- correctness stayed at `sim_diff ~= 6.6e-4 .. 6.8e-4` for forward, `dX`, and `dW`

## Notes

- The operator matches the `torch._grouped_mm(input, mat2, offs, bias=None, out_dtype=None)` surface that is currently usable in this environment.
- `bias` is still unsupported because upstream `torch._grouped_mm` rejects it here.
- Only the Triton quantization path is supported.
- The implementation targets SM90/H200 only.
- The weight-gradient path uses `k_grouped_fp8_gemm_nt_contiguous` because that is the FP8 K-grouped kernel available on SM90 in upstream DeepGEMM.
- The hot path avoids full-buffer zero/fill on the large FP8 workspaces; padding validity is carried by the grouped layout and block plan instead.
