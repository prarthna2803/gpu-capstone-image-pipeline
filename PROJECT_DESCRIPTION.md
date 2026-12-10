# Code Project Description

**Title:** GPU-Accelerated 2D Image Pipeline (Gaussian Blur + Sobel Edges)  
**Course:** CUDA at Scale for the Enterprise — independent capstone  
**Author:** Prarthna Sharma

## Thought process

I wanted the capstone to be something I would keep using after the course: GPU preprocessing for computer vision. Convolution is the operator behind blur, edges, and every CNN layer, and it is the same 2D stencil the lectures used to teach grids, constant memory, and shared-memory tiling. So the project is a two-stage pipeline — 5×5 Gaussian smoothing, then Sobel gradient magnitude — plus a CPU baseline so speedup and correctness are measurable.

This machine is an Apple M1, not an NVIDIA GPU. The assignment allows non-NVIDIA hardware and GPU frameworks, so the demonstrated path is PyTorch on `torch.device("mps")` (Metal Performance Shaders). I still wrote the matching CUDA C++ kernels (`Conv2dGlobalKernel`, `Conv2dSharedKernel`, `SobelEdgeKernel`) so the same algorithm can be built with `nvcc` in a Coursera lab. Host C++ follows the Google C++ Style Guide (2-space indent, PascalCase functions, `kCamelCase` constants, no `using namespace`). Both programs take command-line flags (`--input`, `--output-dir`, `--iterations`, `--help`).

Input data is USC SIPI image 4.2.03 (mandrill), one of the sources listed in the assignment. A scaling sweep up to 2048×2048 shows the pipeline on large images, not only a single 512×512 frame.

## Issues encountered

1. **Timing without a GPU barrier is a lie.** The first MPS numbers were far too fast because the host clock stopped while kernels were still queued. `torch.mps.synchronize()` (and `cudaEventSynchronize` on NVIDIA) made the timings honest.
2. **CPU vs GPU pixel mismatch.** Integer rounding after a 25-tap filter can differ by one gray level. I report max pixel error and treat error ≤ 1 as a pass. The demonstrated run is error 1.
3. **Shared-memory halo.** A 16×16 output tile for a radius-2 filter needs a 20×20 loaded region. Threads have to cooperatively fill the apron, then `__syncthreads()` before the inner product. That is the same lesson as the course tiling labs.
4. **CUDA device lambdas.** An early Sobel kernel used a C++ lambda inside `__global__` code. Older `nvcc` versions reject that, so I replaced it with a `__device__` function (`SampleGray`).
5. **This laptop has no `nvcc`.** I could not execute the CUDA binary here. The Apple GPU path is the verified run; the CUDA sources are for NVIDIA labs and follow the same math.

## Results

On the 512×512 SIPI mandrill, Apple M1 GPU, 20 timed iterations after warm-up:

- CPU Gaussian: **10.109 ms**
- GPU Gaussian: **0.821 ms** (**12.32×**)
- GPU Sobel: **0.829 ms**
- Max pixel error: **1**

GPU convolution scaling:

- 256×256: 0.433 ms (151 MPix/s)
- 512×512: 1.220 ms (215 MPix/s)
- 1024×1024: 2.280 ms (460 MPix/s)
- 2048×2048: 9.573 ms (438 MPix/s)

Throughput rises as the image grows, then levels off near 440–460 MPix/s — the GPU stays busy on large frames. Before/after images, the log, and the CSV are in `output/` and in `artifacts/execution_artifacts.tar.gz`.

## Lessons learned

Memory-bound 2D stencils belong on the GPU. Constant memory is the right place for a tiny filter; shared-memory tiling is what cuts redundant global reads; chained kernels should stay on the device. Honest GPU timing always needs a barrier. A CPU reference plus a max-error check is the only way I trusted the speedup. PyTorch MPS made Apple Silicon usable for this course; writing the CUDA kernels anyway kept the assignment tied to the NVIDIA memory-hierarchy material.

Reproduce: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && ./run.sh --input data/sipi_4.2.03_mandrill.png --iterations 20`
