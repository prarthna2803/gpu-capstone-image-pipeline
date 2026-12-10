#!/usr/bin/env python3
"""GPU image pipeline: 5x5 Gaussian blur chained into Sobel edges.

Primary backend is Apple Silicon GPU through PyTorch MPS (Metal Performance
Shaders). Falls back to CPU only if MPS is unavailable. NVIDIA CUDA C++
kernels live in src/main.cu for Coursera lab / NVIDIA hardware.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

GAUSSIAN_5X5 = np.array(
    [
        [1, 4, 7, 4, 1],
        [4, 16, 26, 16, 4],
        [7, 26, 41, 26, 7],
        [4, 16, 26, 16, 4],
        [1, 4, 7, 4, 1],
    ],
    dtype=np.float32,
) / 273.0


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def gpu_hardware_report(device: torch.device) -> list[str]:
    lines = [
        f"Python: {sys.version.split()[0]}",
        f"PyTorch: {torch.__version__}",
        f"Host: {platform.system()} {platform.release()} ({platform.machine()})",
        f"Compute device: {device}",
    ]
    if device.type == "mps":
        lines.append("GPU API: Metal Performance Shaders (Apple Silicon)")
        lines.append(f"MPS built: {torch.backends.mps.is_built()}")
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            lines.append(f"SoC: {chip}")
        except (OSError, subprocess.CalledProcessError):
            pass
        try:
            gpu = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType"], text=True
            )
            for raw in gpu.splitlines():
                stripped = raw.strip()
                if stripped.startswith(("Chipset Model:", "Total Number of Cores:", "Metal Support:")):
                    lines.append(stripped)
        except (OSError, subprocess.CalledProcessError):
            pass
    elif device.type == "cuda":
        lines.append(f"CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        lines.append("WARNING: no GPU backend found; running on CPU only.")
    return lines


def generate_synthetic(width: int = 1024, height: int = 1024) -> Image.Image:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    arr = np.stack([xv, yv, (xv ^ yv).astype(np.uint8)], axis=-1)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([width // 4, height // 4, 3 * width // 4, 3 * height // 4], outline=(255, 255, 255), width=6)
    draw.rectangle([width // 6, height // 6, width // 3, height // 3], fill=(0, 220, 255))
    return img


def load_input(path: Path | None) -> tuple[Image.Image, str]:
    candidates = []
    if path is not None:
        candidates.append(path)
    candidates.extend(
        [
            DATA_DIR / "sipi_4.2.03_mandrill.png",
            DATA_DIR / "input_sample.png",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            img = Image.open(candidate).convert("RGB")
            return img, str(candidate.relative_to(ROOT) if candidate.is_relative_to(ROOT) else candidate)

    img = generate_synthetic(1024, 1024)
    out = DATA_DIR / "input_sample.png"
    img.save(out)
    return img, str(out.relative_to(ROOT))


def image_to_nchw(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def nchw_to_image(tensor: torch.Tensor, mode: str = "RGB") -> Image.Image:
    cpu = tensor.detach().float().cpu()
    if cpu.ndim == 4:
        cpu = cpu.squeeze(0)
    if cpu.shape[0] in (1, 3):
        cpu = cpu.permute(1, 2, 0)
    arr = cpu.clamp(0, 255).byte().numpy()
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return Image.fromarray(arr, mode=mode)


def gaussian_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = torch.from_numpy(GAUSSIAN_5X5).to(device=device, dtype=dtype)
    return k.view(1, 1, 5, 5).repeat(3, 1, 1, 1)


def sobel_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device).view(1, 1, 3, 3)
    sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device).view(1, 1, 3, 3)
    return sx, sy


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def gaussian_blur(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    return F.conv2d(F.pad(image, (2, 2, 2, 2), mode="replicate"), kernel, groups=3)


def sobel_edges(image: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, sx)
    gy = F.conv2d(padded, sy)
    return torch.sqrt(gx * gx + gy * gy)


def time_op(device: torch.device, iterations: int, fn) -> tuple[float, object]:
    result = fn()
    synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iterations):
        result = fn()
    synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / iterations
    return ms, result


def labeled_panel(img: Image.Image, label: str, size: tuple[int, int] = (512, 512)) -> Image.Image:
    resized = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size[0], size[1] + 36), (12, 16, 28))
    canvas.paste(resized, (0, 36))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 8), label, fill=(230, 236, 255), font=font)
    return canvas


def make_comparison_grid(input_img: Image.Image, cpu_img: Image.Image, gpu_img: Image.Image, edges: Image.Image, path: Path) -> None:
    panels = [
        labeled_panel(input_img, "1. Input"),
        labeled_panel(cpu_img, "2. CPU Gaussian 5x5"),
        labeled_panel(gpu_img, "3. GPU Gaussian 5x5"),
        labeled_panel(edges.convert("RGB"), "4. GPU Sobel edges"),
    ]
    w, h = panels[0].size
    grid = Image.new("RGB", (w * 2 + 16, h * 2 + 16), (8, 10, 18))
    grid.paste(panels[0], (0, 0))
    grid.paste(panels[1], (w + 16, 0))
    grid.paste(panels[2], (0, h + 16))
    grid.paste(panels[3], (w + 16, h + 16))
    grid.save(path)


def make_bar_chart(rows: list[tuple[str, float]], path: Path, title: str) -> None:
    width, height = 1100, 520
    img = Image.new("RGB", (width, height), (10, 14, 26))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
        font_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
        font_small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except OSError:
        font = font_title = font_small = ImageFont.load_default()

    draw.text((40, 20), title, fill=(236, 242, 255), font=font_title)
    plot = (80, 80, width - 40, height - 70)
    pw, ph = plot[2] - plot[0], plot[3] - plot[1]
    max_v = max(v for _, v in rows) * 1.15 if rows else 1.0
    bar_w = pw / (len(rows) * 1.6)
    colors = [(90, 149, 255), (61, 220, 151), (255, 184, 77), (232, 93, 117)]
    for i, (name, value) in enumerate(rows):
        x0 = plot[0] + i * (pw / len(rows)) + bar_w * 0.35
        bh = 0 if max_v == 0 else int(ph * (value / max_v))
        y0 = plot[3] - bh
        color = colors[i % len(colors)]
        draw.rounded_rectangle([x0, y0, x0 + bar_w, plot[3]], radius=8, fill=color)
        draw.text((x0, y0 - 24), f"{value:.2f} ms", fill=(236, 242, 255), font=font_small)
        draw.text((x0, plot[3] + 12), name, fill=(200, 210, 230), font=font)
    img.save(path)


def run_pipeline(args: argparse.Namespace) -> None:
    global OUTPUT_DIR
    OUTPUT_DIR = Path(args.output_dir)
    ensure_dirs()
    device = select_device()
    hw = gpu_hardware_report(device)
    img, source = load_input(Path(args.input) if args.input else None)
    width, height = img.size

    header = [
        "=== GPU Capstone: 2D Image Processing Pipeline ===",
        *hw,
        f"Input image: {source}",
        f"Resolution: {width}x{height} RGB",
        f"Timed iterations: {args.iterations}",
        "",
        "GPU work:",
        "  - 5x5 Gaussian convolution (depthwise, replicate padding)",
        "  - chained Sobel Gx/Gy magnitude on GPU-resident tensors",
        "  - torch.mps.synchronize() hardware barrier around timings",
        "",
    ]
    print("\n".join(header))

    cpu_tensor = image_to_nchw(img)
    kernel_cpu = gaussian_kernel(torch.device("cpu"), torch.float32)
    gpu_tensor = cpu_tensor.to(device)
    kernel_gpu = gaussian_kernel(device, torch.float32)
    sx, sy = sobel_kernels(device, torch.float32)

    # Warm both backends so first-call compile/init is not billed to the CPU.
    _ = gaussian_blur(cpu_tensor, kernel_cpu)
    _ = gaussian_blur(gpu_tensor, kernel_gpu)
    synchronize(device)

    cpu_ms, cpu_out = time_op(torch.device("cpu"), args.iterations, lambda: gaussian_blur(cpu_tensor, kernel_cpu))
    gpu_ms, gpu_out = time_op(device, args.iterations, lambda: gaussian_blur(gpu_tensor, kernel_gpu))
    sobel_ms, edges = time_op(device, args.iterations, lambda: sobel_edges(gpu_out, sx, sy))

    cpu_img = nchw_to_image(cpu_out)
    gpu_img = nchw_to_image(gpu_out)
    edge_img = nchw_to_image(edges, mode="L")
    img.save(OUTPUT_DIR / "input_used.png")
    cpu_img.save(OUTPUT_DIR / "cpu_output.png")
    gpu_img.save(OUTPUT_DIR / "gpu_output.png")
    edge_img.save(OUTPUT_DIR / "sobel_edges.png")

    cpu_np = np.array(cpu_img, dtype=np.int16)
    gpu_np = np.array(gpu_img, dtype=np.int16)
    max_diff = int(np.max(np.abs(cpu_np - gpu_np)))
    speedup = cpu_ms / gpu_ms if gpu_ms > 0 else float("inf")

    summary = [
        f"CPU 2D convolution:            {cpu_ms:.3f} ms",
        f"GPU 2D convolution ({device}): {gpu_ms:.3f} ms  ({speedup:.2f}x vs CPU)",
        f"GPU Sobel edges:               {sobel_ms:.3f} ms",
        f"Max pixel error (CPU vs GPU):  {max_diff}  (tolerance <= 1)",
        "",
    ]
    print("\n".join(summary))

    scale_rows = []
    print("Resolution scaling (GPU convolution only):")
    for dim in args.scales:
        synth = generate_synthetic(dim, dim)
        t = image_to_nchw(synth).to(device)
        k = gaussian_kernel(device, torch.float32)
        _ = gaussian_blur(t, k)
        synchronize(device)
        ms, _ = time_op(device, max(5, args.iterations // 2), lambda t=t, k=k: gaussian_blur(t, k))
        mpix = (dim * dim) / 1e6
        throughput = mpix / (ms / 1000.0)
        scale_rows.append((dim, ms, throughput))
        print(f"  {dim:4d}x{dim:<4d}  {ms:8.3f} ms   {throughput:8.1f} MPix/s")

    make_comparison_grid(img, cpu_img, gpu_img, edge_img, OUTPUT_DIR / "comparison_grid.png")
    make_bar_chart(
        [
            ("CPU conv", cpu_ms),
            ("GPU conv", gpu_ms),
            ("GPU Sobel", sobel_ms),
        ],
        OUTPUT_DIR / "benchmark_chart.png",
        "Kernel time on the demonstrated image (lower is better)",
    )

    csv_path = OUTPUT_DIR / "benchmark_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Implementation", "Width", "Height", "ExecutionTime_ms", "Speedup_vs_CPU", "MaxPixelError", "MPixels_per_sec"]
        )
        mp = (width * height) / 1e6
        writer.writerow(["CPU_PyTorch", width, height, round(cpu_ms, 4), 1.0, 0, round(mp / (cpu_ms / 1000.0), 2)])
        writer.writerow(
            ["GPU_Conv2D", width, height, round(gpu_ms, 4), round(speedup, 2), max_diff, round(mp / (gpu_ms / 1000.0), 2)]
        )
        writer.writerow(["GPU_Sobel", width, height, round(sobel_ms, 4), "N/A", 0, round(mp / (sobel_ms / 1000.0), 2)])
        for dim, ms, throughput in scale_rows:
            writer.writerow([f"GPU_Conv2D_scale_{dim}", dim, dim, round(ms, 4), "N/A", "N/A", round(throughput, 2)])

    log_path = OUTPUT_DIR / "execution.log"
    scale_text = "\n".join(
        f"  {dim}x{dim}: {ms:.3f} ms ({throughput:.1f} MPix/s)" for dim, ms, throughput in scale_rows
    )
    log_path.write_text(
        "\n".join(header)
        + "\n".join(summary)
        + "Resolution scaling:\n"
        + scale_text
        + "\n\nArtifacts:\n"
        + "  output/input_used.png\n"
        + "  output/cpu_output.png\n"
        + "  output/gpu_output.png\n"
        + "  output/sobel_edges.png\n"
        + "  output/comparison_grid.png\n"
        + "  output/benchmark_chart.png\n"
        + "  output/benchmark_results.csv\n",
        encoding="utf-8",
    )
    print(f"Wrote {csv_path.relative_to(ROOT)} and {log_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU Gaussian + Sobel image pipeline (Apple MPS / CUDA)"
    )
    parser.add_argument(
        "--input",
        help="Path to an RGB image (default: data/sipi_4.2.03_mandrill.png)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for PNG, CSV, and log artifacts (default: output/)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
        help="Timed iterations after warm-up (default: 20)",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[256, 512, 1024, 2048],
        help="Square resolutions for the GPU scaling sweep",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
