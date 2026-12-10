# Presentation script (about 7 minutes)

Use `docs/capstone_presentation.pptx` in Presenter View. Target 5–10 minutes. Screen-record this deck plus a live `./run.sh` if the assignment wants a demonstration video.

---

**Slide 1 — Title (30s)**  
This is my independent project for CUDA at Scale for the Enterprise: a GPU image pipeline that blurs an image with a 5×5 Gaussian and then runs Sobel edge detection. I implemented it on Apple Silicon with PyTorch MPS, and I also wrote the matching CUDA C++ kernels from the course.

**Slide 2 — Why this project (45s)**  
I wanted something I would actually reuse: vision preprocessing. Convolution is memory-bound, uses a 2D grid, and is the same stencil the course used to teach constant memory, shared-memory tiling, and kernel timing. The assignment allows non-NVIDIA GPUs, which matters because this machine is an Apple M1, not an NVIDIA card.

**Slide 3 — Pipeline (60s)**  
Input RGB image, from the USC SIPI mandrill. Stage one is a 5×5 Gaussian with replicate padding. Stage two converts to luma and applies Sobel Gx and Gy, then the gradient magnitude. The CPU does the same Gaussian so I can report speedup and a max pixel error.

**Slide 4 — How the GPU is used (75s)**  
On Apple Silicon, tensors move to `torch.device("mps")`. `conv2d` is compiled to Metal Performance Shaders and runs on the 7-core M1 GPU. I call `torch.mps.synchronize()` before stopping the clock so I am not timing queued work.  
On NVIDIA, the same algorithm is three CUDA kernels: global+constant convolution, shared-memory tiled convolution with a 20×20 halo, and Sobel on device memory. Filter taps live in `__constant__` memory.

**Slide 5 — Visual proof (60s)**  
Four panels: original mandrill, CPU blur, GPU blur, Sobel edges. The two blurs match. Edges pick up fur, eyes, and the snout. Those files are committed in `output/` with the log and CSV.

**Slide 6 — Numbers (75s)**  
On the 512×512 SIPI mandrill, CPU convolution is 10.109 ms. The Apple GPU does the same op in 0.821 ms — 12.32× faster — with a max pixel error of 1. Sobel is 0.829 ms on the GPU. In the scaling sweep, throughput climbs from 151 MPix/s at 256² to 460 MPix/s at 1024², which is the “at scale” point: larger images keep the GPU busy.

**Slide 7 — Course concepts (45s)**  
2D thread blocks, constant memory for the 5×5 taps, shared-memory tiling to cut redundant global reads, chained kernels without extra host copies, and GPU events / MPS barriers for honest timing. That is the course, applied to an image pipeline.

**Slide 8 — Close (30s)**  
Repo follows the Coursera template: `src`, `data`, `bin`, `lib`, `INSTALL`, `Makefile`, `run.sh`. To reproduce: install requirements and run `./run.sh`. Thank you.

---

## Live demo (optional, +2 min)

```bash
source .venv/bin/activate
./run.sh
open output/comparison_grid.png
```

Point at `Compute device: mps` in the log so reviewers see the GPU was used.
