# Coursera form — paste these answers

Do the two upload/URL steps first (repo + video), then paste.

---

## Project Title

```
GPU-Accelerated 2D Image Pipeline: Gaussian Blur and Sobel Edges
```

---

## Code repository URL

1. Create a **public** GitHub repository named `gpu-capstone-image-pipeline` (no README, no .gitignore on GitHub — this folder already has them).
2. In Terminal:

```bash
cd /Users/prarthnasharma/Downloads/gpu-capstone-image-pipeline
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/gpu-capstone-image-pipeline.git
git push -u origin main
```

3. Open the GitHub page, confirm **Public**, then paste that URL (example shape):

```
https://github.com/YOUR_GITHUB_USERNAME/gpu-capstone-image-pipeline
```

Reviewers must be able to open it without logging in.

---

## Proof of execution artifacts (file upload)

Upload this file (zip, not 7zip):

```
/Users/prarthnasharma/Downloads/gpu-capstone-image-pipeline/artifacts/execution_artifacts.tar.gz
```

In Coursera: **Upload File**. It contains:

- `before_input_sipi_mandrill.png`
- `after_cpu_gaussian.png`
- `after_gpu_gaussian.png`
- `after_gpu_sobel_edges.png`
- `comparison_grid_before_after.png`
- `benchmark_chart.png`
- `benchmark_results.csv`
- `execution.log` (shows `Compute device: mps` and timings)

---

## Code Project Description (paste the whole block)

```
I built a GPU image pipeline that applies a 5x5 Gaussian blur and then Sobel edge detection, and I benchmarked it against a CPU baseline. Convolution is the core primitive behind computer-vision preprocessing, which is what I want to use after this course, so the project applies the memory-hierarchy and 2D-kernel labs rather than rewriting CPU threads.

This machine is an Apple M1. The assignment allows non-NVIDIA GPUs and GPU frameworks, so the demonstrated path is PyTorch on torch.device("mps") (Metal Performance Shaders). Matching CUDA C++ kernels are in src/kernels.cuh: global+constant convolution, tiled shared-memory convolution, and a chained Sobel kernel. Host C++ follows the Google C++ Style Guide. Both programs take command-line flags (--input, --output-dir, --iterations, --help). Input is the USC SIPI mandrill (4.2.03), a data source listed in the assignment. A scaling sweep up to 2048x2048 shows the pipeline on large images.

Issues I hit: (1) MPS timings were wrong until I added torch.mps.synchronize() so the host clock waits for the GPU; (2) integer rounding after a 25-tap filter can differ by one gray level, so I report max pixel error and treat error <= 1 as a pass; (3) a radius-2 filter on 16x16 tiles needs a 20x20 shared-memory halo and __syncthreads(); (4) a device lambda in Sobel did not port to older nvcc, so I used a __device__ function; (5) this laptop has no nvcc, so the CUDA binary is for NVIDIA labs while Apple GPU is the verified run.

Results on the 512x512 mandrill, Apple M1 GPU, 20 timed iterations: CPU Gaussian 10.109 ms, GPU Gaussian 0.821 ms (12.32x), GPU Sobel 0.829 ms, max pixel error 1. GPU throughput went from 151 MPix/s at 256x256 to 460 MPix/s at 1024x1024, then 438 MPix/s at 2048x2048. Proof is in the uploaded tar.gz and in output/.

Lesson: memory-bound 2D stencils belong on the GPU; honest GPU timing always needs a barrier; a CPU reference plus max-error check is how I trusted the speedup.

Reproduce: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && ./run.sh --input data/sipi_4.2.03_mandrill.png --iterations 20
```

---

## Project Presentation / Demonstration URL

Coursera wants a **link a reviewer can open**, usually an unlisted YouTube or a public Google Drive video.

1. Open `docs/capstone_presentation.pptx` (or `docs/index.html` in a browser; arrow keys change slides).
2. Keep `docs/PRESENTATION_SCRIPT.md` next to it and talk for about 7 minutes.
3. Screen-record (QuickTime Player → File → New Screen Recording). Optionally run `./run.sh` and show `Compute device: mps`.
4. Upload to YouTube as **Unlisted**, or Google Drive with **Anyone with the link can view**.
5. Paste that URL here.

Do not paste `https://example.com`. The field must open your recording.
