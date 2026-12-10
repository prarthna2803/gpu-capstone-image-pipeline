# Short project description

**GPU-Accelerated 2D Image Processing Pipeline**  
CUDA at Scale for the Enterprise — independent capstone  
Prarthna Sharma

I built a GPU image pipeline that applies a 5×5 Gaussian blur and then Sobel edge detection, and I benchmarked it against a CPU baseline. Convolution is the core primitive behind almost every computer-vision preprocessor I want to use after this course, so the project is a direct application of the memory-hierarchy and 2D-kernel labs rather than a toy rewrite of CPU threads.

The demonstrated run uses the Apple M1 GPU through PyTorch’s MPS backend (Metal Performance Shaders). The assignment explicitly allows non-NVIDIA GPUs and GPU frameworks. Equivalent CUDA C++ kernels are in `src/kernels.cuh`: global+constant convolution, tiled shared-memory convolution, and a chained Sobel kernel. Input data is the USC SIPI mandrill (`4.2.03`), one of the image sources listed in the assignment.

Proof of execution is committed in `output/`: `execution.log`, `benchmark_results.csv`, before/after PNGs, a comparison grid, and a timing chart. On the Apple M1 GPU the Gaussian stage ran in **0.821 ms versus 10.109 ms on CPU (12.32×)**, with a max pixel error of 1. GPU throughput rose from 151 MPix/s at 256² to 460 MPix/s at 1024².

To reproduce: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && ./run.sh`. See `INSTALL` and `README.md`.
