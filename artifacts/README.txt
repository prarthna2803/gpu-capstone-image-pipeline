Proof of execution — GPU 2D image pipeline
Apple M1 GPU (Metal / PyTorch MPS)

before_input_sipi_mandrill.png   Input (USC SIPI 4.2.03 mandrill)
after_cpu_gaussian.png           CPU 5x5 Gaussian
after_gpu_gaussian.png           GPU 5x5 Gaussian (must match CPU)
after_gpu_sobel_edges.png        GPU Sobel magnitude
comparison_grid_before_after.png Four-panel summary
benchmark_chart.png              CPU vs GPU times
benchmark_results.csv            Numeric timings, including 2048x2048 scale
execution.log                    Device = mps, 12.32x speedup, max error 1
