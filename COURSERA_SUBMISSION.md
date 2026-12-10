# Coursera peer-review fields

Paste these into the assignment form. Replace `YOUR_PUBLIC_REPO_URL` after you push to GitHub (see the last section).

## 1. URL pointing to a code repository

```
https://github.com/prarthna2803/gpu-capstone-image-pipeline
```

The repository must be **public**. Reviewers cannot open private GitHub repos or Cursor-only remotes.

## 2. Short text description of your work

GPU-Accelerated 2D Image Processing Pipeline for CUDA at Scale for the Enterprise. I implemented a multi-stage GPU pipeline (5x5 Gaussian blur chained into Sobel edge detection) and benchmarked it against a CPU baseline. The demonstrated run uses an Apple M1 GPU through PyTorch MPS / Metal Performance Shaders; matching CUDA C++ kernels (global+constant memory, tiled shared memory, chained Sobel) are included for NVIDIA labs. Input is the USC SIPI mandrill (4.2.03). On the M1 GPU, Gaussian convolution took 0.821 ms vs 10.109 ms on CPU (12.32x) with max pixel error 1. Proof of execution is in output/ (log, CSV, images). Reproduce with: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && ./run.sh

## 3. Proof of code execution

Point reviewers at these committed files (do not upload a private Drive folder if the repo already contains them):

- `output/execution.log`
- `output/benchmark_results.csv`
- `output/comparison_grid.png`
- `output/gpu_output.png`
- `output/sobel_edges.png`
- `output/benchmark_chart.png`

## 4. Project presentation / demonstration (5–10 minutes)

1. Open `docs/capstone_presentation.pptx`.
2. Open `docs/PRESENTATION_SCRIPT.md` in presenter notes or a second window.
3. Screen-record slides (about 7 minutes). Optionally run `./run.sh` live and show `Compute device: mps` in the log.
4. Upload the recording where Coursera asks for the demonstration.

## 5. Publish the repo (required)

This folder is not a public GitHub repository until you push it.

```bash
cd /Users/prarthnasharma/Downloads/gpu-capstone-image-pipeline
git init -b main
git add .
git status   # confirm .venv is NOT listed
git commit -m "Add GPU image pipeline capstone with execution artifacts."

# Create an empty PUBLIC repository on github.com, then:
git remote add origin https://github.com/YOUR_USERNAME/gpu-capstone-image-pipeline.git
git push -u origin main
```

Set the repository to **Public**. Paste the GitHub URL into field 1.
