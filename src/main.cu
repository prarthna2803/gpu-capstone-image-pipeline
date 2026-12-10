#include "kernels.cuh"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Host reference 2D Gaussian blur for accuracy and speedup verification
void conv2dCPU(const cv::Mat& src, cv::Mat& dst, const float* kernel)
{
    dst.create(src.size(), src.type());
    int channels = src.channels();
    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            for (int ch = 0; ch < channels; ++ch) {
                float sum = 0.0f;
                for (int fy = -FILTER_RADIUS; fy <= FILTER_RADIUS; ++fy) {
                    int rr = std::min(std::max(r + fy, 0), src.rows - 1);
                    for (int fx = -FILTER_RADIUS; fx <= FILTER_RADIUS; ++fx) {
                        int cc = std::min(std::max(c + fx, 0), src.cols - 1);
                        float w = kernel[(fy + FILTER_RADIUS) * FILTER_DIAMETER + (fx + FILTER_RADIUS)];
                        sum += src.ptr<unsigned char>(rr)[cc * channels + ch] * w;
                    }
                }
                dst.ptr<unsigned char>(r)[c * channels + ch] =
                    static_cast<unsigned char>(std::min(std::max(sum, 0.0f), 255.0f));
            }
        }
    }
}

// Generates a high-resolution synthetic test pattern if no external image is supplied
cv::Mat generateSyntheticTestImage(int width, int height)
{
    cv::Mat img(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            unsigned char r = static_cast<unsigned char>((x * 255) / width);
            unsigned char g = static_cast<unsigned char>((y * 255) / height);
            unsigned char b = static_cast<unsigned char>(((x ^ y) & 0xFF));
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(b, g, r);
        }
    }
    cv::circle(img, cv::Point(width / 2, height / 2), height / 4, cv::Scalar(255, 255, 255), 4);
    cv::rectangle(img, cv::Point(width / 6, height / 6), cv::Point(width / 3, height / 3), cv::Scalar(0, 220, 255), -1);
    return img;
}

int main(int argc, char** argv)
{
    std::string inputPath = (argc > 1) ? argv[1] : "data/input_sample.png";
    cv::Mat h_img = cv::imread(inputPath, cv::IMREAD_COLOR);

    if (h_img.empty()) {
        std::cout << "[INFO] No external image found at " << inputPath
                  << ". Generating 1024x1024 synthetic benchmark image...\n";
        h_img = generateSyntheticTestImage(1024, 1024);
        cv::imwrite("data/input_sample.png", h_img);
    }

    int width = h_img.cols;
    int height = h_img.rows;
    int channels = h_img.channels();
    size_t imgBytes = static_cast<size_t>(width) * height * channels * sizeof(unsigned char);
    size_t grayBytes = static_cast<size_t>(width) * height * sizeof(unsigned char);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=== GPU Capstone: CUDA 2D Image Processing & Memory Benchmark ===\n";
    std::cout << "Device: " << prop.name << " | SMs: " << prop.multiProcessorCount << "\n";
    std::cout << "Image Resolution: " << width << "x" << height << " (" << channels << " channels)\n\n";

    // 5x5 Gaussian Smoothing Kernel
    float h_gaussian[FILTER_AREA] = {
        1/273.f,  4/273.f,  7/273.f,  4/273.f, 1/273.f,
        4/273.f, 16/273.f, 26/273.f, 16/273.f, 4/273.f,
        7/273.f, 26/273.f, 41/273.f, 26/273.f, 7/273.f,
        4/273.f, 16/273.f, 26/273.f, 16/273.f, 4/273.f,
        1/273.f,  4/273.f,  7/273.f,  4/273.f, 1/273.f
    };

    CUDA_CHECK(cudaMemcpyToSymbol(d_constFilter, h_gaussian, FILTER_AREA * sizeof(float)));

    // 1. CPU Baseline Timing
    cv::Mat h_cpuOut;
    auto cpuStart = std::chrono::high_resolution_clock::now();
    conv2dCPU(h_img, h_cpuOut, h_gaussian);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    cv::imwrite("output/cpu_output.png", h_cpuOut);

    // Allocate Device Buffers
    unsigned char *d_in = nullptr, *d_outGlobal = nullptr, *d_outShared = nullptr, *d_outSobel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, imgBytes));
    CUDA_CHECK(cudaMalloc(&d_outGlobal, imgBytes));
    CUDA_CHECK(cudaMalloc(&d_outShared, imgBytes));
    CUDA_CHECK(cudaMalloc(&d_outSobel, grayBytes));

    CUDA_CHECK(cudaMemcpy(d_in, h_img.data, imgBytes, cudaMemcpyHostToDevice));

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((width + TILE_WIDTH - 1) / TILE_WIDTH, (height + TILE_WIDTH - 1) / TILE_WIDTH);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up run
    conv2dGlobalKernel<<<grid, block>>>(d_in, d_outGlobal, width, height, channels);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int ITERATIONS = 20;

    // 2. GPU Global + Constant Memory Timing
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERATIONS; ++i) {
        conv2dGlobalKernel<<<grid, block>>>(d_in, d_outGlobal, width, height, channels);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpuGlobalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuGlobalMs, start, stop));
    gpuGlobalMs /= ITERATIONS;

    // 3. GPU Tiled Shared + Constant Memory Timing
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERATIONS; ++i) {
        conv2dSharedKernel<<<grid, block>>>(d_in, d_outShared, width, height, channels);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpuSharedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuSharedMs, start, stop));
    gpuSharedMs /= ITERATIONS;

    // 4. GPU Sobel Edge Detection Pipeline Stage
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERATIONS; ++i) {
        sobelEdgeKernel<<<grid, block>>>(d_outShared, d_outSobel, width, height, channels);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpuSobelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuSobelMs, start, stop));
    gpuSobelMs /= ITERATIONS;

    // Retrieve GPU outputs
    cv::Mat h_gpuGlobal(height, width, h_img.type());
    cv::Mat h_gpuShared(height, width, h_img.type());
    cv::Mat h_gpuSobel(height, width, CV_8UC1);

    CUDA_CHECK(cudaMemcpy(h_gpuGlobal.data, d_outGlobal, imgBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gpuShared.data, d_outShared, imgBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gpuSobel.data, d_outSobel, grayBytes, cudaMemcpyDeviceToHost));

    cv::imwrite("output/gpu_global_output.png", h_gpuGlobal);
    cv::imwrite("output/gpu_shared_output.png", h_gpuShared);
    cv::imwrite("output/sobel_edges.png", h_gpuSobel);

    // Verify numerical accuracy against CPU
    double maxDiff = cv::norm(h_cpuOut, h_gpuShared, cv::NORM_INF);

    std::cout << "CPU 2D Convolution Time:         " << cpuMs << " ms\n";
    std::cout << "GPU Global+Constant Conv Time:   " << gpuGlobalMs << " ms (Speedup: " << cpuMs / gpuGlobalMs << "x)\n";
    std::cout << "GPU Shared+Constant Conv Time:   " << gpuSharedMs << " ms (Speedup: " << cpuMs / gpuSharedMs << "x)\n";
    std::cout << "GPU Sobel Edge Detection Time:   " << gpuSobelMs << " ms\n";
    std::cout << "Max Pixel Error (CPU vs Shared): " << maxDiff << " (tolerance <= 1)\n";

    // Write CSV benchmark artifact
    std::ofstream csv("output/benchmark_results.csv");
    csv << "Implementation,Width,Height,ExecutionTime_ms,Speedup_vs_CPU,MaxPixelError\n";
    csv << "CPU_SingleThread," << width << "," << height << "," << cpuMs << ",1.0,0\n";
    csv << "GPU_Global_Constant," << width << "," << height << "," << gpuGlobalMs << "," << (cpuMs / gpuGlobalMs) << "," << maxDiff << "\n";
    csv << "GPU_Shared_Constant," << width << "," << height << "," << gpuSharedMs << "," << (cpuMs / gpuSharedMs) << "," << maxDiff << "\n";
    csv << "GPU_Sobel_Edge," << width << "," << height << "," << gpuSobelMs << ",N/A,0\n";
    csv.close();

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_outGlobal));
    CUDA_CHECK(cudaFree(d_outShared));
    CUDA_CHECK(cudaFree(d_outSobel));

    return 0;
}