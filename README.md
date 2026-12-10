# GPU-Accelerated 2D Image Processing Pipeline

**Course:** CUDA at Scale for the Enterprise (Coursera) — independent capstone  
**Author:** Prarthna Sharma  
**Hardware demonstrated:** Apple M1 GPU, 7-core, Metal 3, via PyTorch MPS  
**NVIDIA path:** custom CUDA C++ kernels (`src/main.cu`, `src/kernels.cuh`)

This project is a multi-stage GPU image pipeline: a 5×5 Gaussian blur chained into Sobel gradient edge detection, with a CPU baseline, correctness check, and resolution scaling study. It exists because convolution is the workhorse of computer-vision preprocessing, and the course’s memory-hierarchy labs (global vs constant vs shared memory, 2D grids, kernel timing) map directly onto it.

The assignment allows non-NVIDIA GPUs. This repository is built and timed on **Apple Silicon**. Equivalent CUDA C++ kernels are included so the same algorithm can be compiled with `nvcc` in a Coursera lab or any NVIDIA workstation.

## Overview

Two implementations compute the same pipeline:

1. **Apple Silicon GPU (demonstrated, default)** — `src/run_apple_gpu.py`  
   PyTorch `conv2d` on `torch.device("mps")`. The MPS backend lowers the ops to Metal Performance Shaders that execute on the Apple GPU. Timings use `torch.mps.synchronize()` so the host clock waits for the GPU.

2. **NVIDIA CUDA C++ (optional, Coursera lab)** — `src/main.cu` + `src/kernels.cuh`  
   - `conv2dGlobalKernel`: 16×16 blocks, global image reads, `__constant__` filter  
   - `conv2dSharedKernel`: 16×16 output tile + 2-pixel halo in `__shared__` memory  
   - `sobelEdgeKernel`: chained on device memory, no extra host round-trip  

## How GPU hardware is used

| Step | Apple GPU (MPS) | NVIDIA CUDA |
| --- | --- | --- |
| Move data | `tensor.to("mps")` | `cudaMemcpy` host → device |
| Filter weights | GPU tensor | `cudaMemcpyToSymbol` → `__constant__` |
| Blur | `F.conv2d` → Metal GPU kernels | custom 2D convolution kernels |
| Edges | Sobel `conv2d` on GPU tensors | `sobelEdgeKernel` |
| Sync / time | `torch.mps.synchronize()` | `cudaEventElapsedTime` |

This is not multithreaded CPU code. If the Apple path cannot see a GPU, `output/execution.log` will say `Compute device: cpu` and the run is invalid for this assignment.

## Results (Apple M1 GPU)

Measured on the USC SIPI mandrill (`4.2.03`, 512×512 RGB), 20 timed iterations after warm-up. Full transcript: `output/execution.log`.

| Implementation | Time | Speedup vs CPU | Max pixel error |
| --- | --- | --- | --- |
| CPU PyTorch conv | 10.109 ms | 1.00× | 0 |
| Apple GPU Gaussian | 0.821 ms | **12.32×** | 1 |
| Apple GPU Sobel | 0.829 ms | — | — |

GPU convolution scaling (same kernel, synthetic RGB images):

| Resolution | GPU time | Throughput |
| --- | --- | --- |
| 256×256 | 0.433 ms | 151 MPix/s |
| 512×512 | 1.220 ms | 215 MPix/s |
| 1024×1024 | 2.280 ms | 460 MPix/s |
| 2048×2048 | 9.573 ms | 438 MPix/s |

Larger images keep the GPU busy; throughput rises from 151 to about 460 megapixels per second.

## Proof of execution

Committed under `output/`:

- `execution.log` — device name, Metal info, timings  
- `benchmark_results.csv` — numeric results  
- `input_used.png`, `cpu_output.png`, `gpu_output.png`, `sobel_edges.png`  
- `comparison_grid.png` — four-panel before/after  
- `benchmark_chart.png` — kernel times  

## Data

Primary input is [USC SIPI image 4.2.03 (mandrill)](https://sipi.usc.edu/database/database.php?volume=misc), one of the data sources listed in the assignment. See `data/README.md`.

## Code organization

Follows the [Coursera project template](https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate):

```
bin/          built CUDA executable (gitignored binary)
data/         SIPI mandrill + optional synthetic image
lib/          notes on third-party libraries (none vendored)
src/          kernels.cuh, main.cu, run_apple_gpu.py
output/       logs, CSV, input/output images (proof of execution)
docs/         presentation deck + speaker script
README.md
INSTALL
Makefile
run.sh
requirements.txt
PROJECT_DESCRIPTION.md
```

## Build and run

Full OS-specific install: [`INSTALL`](INSTALL). Host C++ follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (2-space indent, PascalCase functions, `kCamelCase` constants, no `using namespace`). CUDA keywords (`__global__`, `__shared__`, `__constant__`) are required by the language.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

| File | Role |
| --- | --- |
| `Makefile` | `make apple` (default) or `make cuda` |
| `run.sh` | Detects NVIDIA vs Apple and runs the matching binary |
| `requirements.txt` | PyTorch, Pillow, NumPy |

## Command-line arguments

Both programs take flags that change input, output, and how many GPU iterations are timed.

Apple GPU / PyTorch:

```bash
python src/run_apple_gpu.py --help
./run.sh --input data/sipi_4.2.03_mandrill.png --iterations 30
./run.sh --output-dir output --scales 256 512 1024 2048
```

| Flag | Meaning |
| --- | --- |
| `--input PATH` | RGB image (default: SIPI mandrill) |
| `--output-dir DIR` | Where PNG, CSV, and log files are written |
| `--iterations N` | Timed GPU iterations after warm-up |
| `--scales N N ...` | Square sizes for the large-image sweep |
| `--help` | Print usage |

NVIDIA CUDA:

```bash
make cuda
./bin/capstone_pipeline.exe --help
./bin/capstone_pipeline.exe --input data/sipi_4.2.03_mandrill.png --iterations 20 --output-dir output
```

| Flag | Meaning |
| --- | --- |
| `--input PATH` | RGB image |
| `--output-dir DIR` | Artifact directory |
| `--iterations N` | Timed GPU iterations |
| `--width N`, `--height N` | Synthetic size if the image is missing |
| `--help` | Print usage |

## Presentation and Coursera form

- Deck: `docs/capstone_presentation.pptx` (5–10 minutes)
- Speaker script: `docs/PRESENTATION_SCRIPT.md`
- Short Coursera write-up: `PROJECT_DESCRIPTION.md`
- Paste-ready peer-review fields: `COURSERA_SUBMISSION.md`

## License

MIT. SIPI test images are used for academic demonstration as published by USC SIPI.
