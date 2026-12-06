"""Device-resident CUDA versus Triton RMSNorm and an offline compilation check."""

import argparse
import json
from pathlib import Path

import triton
import triton.language as tl


@triton.jit
def rms_norm(x, weight, output, cols: tl.constexpr, eps: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    cols_index = tl.arange(0, tile)
    mask = cols_index < cols
    values = tl.load(x + row * cols + cols_index, mask=mask, other=0)
    gain = tl.load(weight + cols_index, mask=mask, other=0)
    rms_inv = tl.rsqrt(tl.sum(values * values, axis=0) / cols + eps)
    tl.store(output + row * cols + cols_index, values * rms_inv * gain, mask=mask)


def compile_offline(destination: Path):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(
        rms_norm,
        signature={
            "x": "*fp32",
            "weight": "*fp32",
            "output": "*fp32",
            "cols": "constexpr",
            "eps": "constexpr",
            "tile": "constexpr",
        },
        constexprs={"cols": 896, "eps": 1e-6, "tile": 1024},
    )
    for arch in (80, 89, 90):
        kernel = triton.compile(
            source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4}
        )
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"rms_norm_sm{arch}.ptx").write_text(kernel.asm["ptx"])
        (destination / f"rms_norm_sm{arch}.cubin").write_bytes(kernel.asm["cubin"])
        print(f"Compiled Triton RMSNorm for sm_{arch}")


def compare():
    import torch
    from _engine import _launch_rms_norm
    from triton.testing import do_bench_cudagraph

    generator = torch.Generator(device="cuda").manual_seed(51)
    for rows in (1, 8, 32, 256):
        for cols in (896, 897):
            x = torch.randn((rows, cols), device="cuda", generator=generator)
            weight = torch.randn((cols,), device="cuda", generator=generator)
            cuda_result, triton_result = torch.empty_like(x), torch.empty_like(x)
            epsilon = 1e-6

            def cuda_call():
                _launch_rms_norm(
                    x.data_ptr(),
                    weight.data_ptr(),
                    cuda_result.data_ptr(),
                    rows,
                    cols,
                    epsilon,
                    torch.cuda.current_stream().cuda_stream,
                )

            def triton_call():
                rms_norm[(rows,)](
                    x,
                    weight,
                    triton_result,
                    cols,
                    epsilon,
                    triton.next_power_of_2(cols),
                    num_warps=4,
                )

            cuda_call()
            triton_call()
            oracle = x * (x.square().mean(-1, keepdim=True) + epsilon).rsqrt() * weight
            torch.testing.assert_close(cuda_result, oracle, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(triton_result, oracle, rtol=2e-5, atol=2e-5)
            print(
                json.dumps(
                    {
                        "gpu": torch.cuda.get_device_name(),
                        "rows": rows,
                        "cols": cols,
                        "cuda_us": 1000 * do_bench_cudagraph(cuda_call),
                        "triton_us": 1000 * do_bench_cudagraph(triton_call),
                        "max_cuda_triton_difference": (cuda_result - triton_result)
                        .abs()
                        .max()
                        .item(),
                    }
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", type=Path, metavar="ARTIFACT_DIR")
    args = parser.parse_args()
    if args.compile_only:
        compile_offline(args.compile_only)
    else:
        compare()
