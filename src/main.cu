#include "kernels.cuh"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include <opencv2/opencv.hpp>

namespace {

struct Options {
  std::string input_path = "data/sipi_4.2.03_mandrill.png";
  std::string output_dir = "output";
  int iterations = 20;
  int synth_width = 1024;
  int synth_height = 1024;
};

void PrintUsage(const char* argv0) {
  std::cout
      << "GPU 2D image pipeline (Gaussian 5x5 + Sobel)\n"
      << "Usage: " << argv0 << " [options]\n"
      << "  --input PATH         Input RGB image (default: "
         "data/sipi_4.2.03_mandrill.png)\n"
      << "  --output-dir DIR     Directory for PNG/CSV artifacts "
         "(default: output)\n"
      << "  --iterations N       Timed GPU iterations after warm-up "
         "(default: 20)\n"
      << "  --width N            Synthetic image width if input is missing "
         "(default: 1024)\n"
      << "  --height N           Synthetic image height if input is missing "
         "(default: 1024)\n"
      << "  --help               Show this message\n";
}

bool ParseCommandLine(int argc, char** argv, Options* opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--input") {
      const char* value = need_value("--input");
      if (value == nullptr) {
        return false;
      }
      opt->input_path = value;
    } else if (arg == "--output-dir") {
      const char* value = need_value("--output-dir");
      if (value == nullptr) {
        return false;
      }
      opt->output_dir = value;
    } else if (arg == "--iterations") {
      const char* value = need_value("--iterations");
      if (value == nullptr) {
        return false;
      }
      opt->iterations = std::atoi(value);
    } else if (arg == "--width") {
      const char* value = need_value("--width");
      if (value == nullptr) {
        return false;
      }
      opt->synth_width = std::atoi(value);
    } else if (arg == "--height") {
      const char* value = need_value("--height");
      if (value == nullptr) {
        return false;
      }
      opt->synth_height = std::atoi(value);
    } else if (!arg.empty() && arg[0] != '-') {
      // Positional input path, so older run.sh invocations still work.
      opt->input_path = arg;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }
  if (opt->iterations < 1) {
    opt->iterations = 1;
  }
  return true;
}

void Conv2dCpu(const cv::Mat& src, cv::Mat* dst, const float* kernel) {
  dst->create(src.size(), src.type());
  const int channels = src.channels();
  for (int r = 0; r < src.rows; ++r) {
    for (int c = 0; c < src.cols; ++c) {
      for (int ch = 0; ch < channels; ++ch) {
        float sum = 0.0f;
        for (int fy = -kFilterRadius; fy <= kFilterRadius; ++fy) {
          const int rr = std::min(std::max(r + fy, 0), src.rows - 1);
          for (int fx = -kFilterRadius; fx <= kFilterRadius; ++fx) {
            const int cc = std::min(std::max(c + fx, 0), src.cols - 1);
            const float weight =
                kernel[(fy + kFilterRadius) * kFilterDiameter +
                       (fx + kFilterRadius)];
            sum += src.ptr<unsigned char>(rr)[cc * channels + ch] * weight;
          }
        }
        dst->ptr<unsigned char>(r)[c * channels + ch] =
            static_cast<unsigned char>(std::min(std::max(sum, 0.0f), 255.0f));
      }
    }
  }
}

cv::Mat GenerateSyntheticTestImage(int width, int height) {
  cv::Mat img(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const unsigned char red =
          static_cast<unsigned char>((x * 255) / width);
      const unsigned char green =
          static_cast<unsigned char>((y * 255) / height);
      const unsigned char blue = static_cast<unsigned char>((x ^ y) & 0xFF);
      img.at<cv::Vec3b>(y, x) = cv::Vec3b(blue, green, red);
    }
  }
  cv::circle(img, cv::Point(width / 2, height / 2), height / 4,
             cv::Scalar(255, 255, 255), 4);
  cv::rectangle(img, cv::Point(width / 6, height / 6),
                cv::Point(width / 3, height / 3), cv::Scalar(0, 220, 255),
                -1);
  return img;
}

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty() || dir.back() == '/') {
    return dir + name;
  }
  return dir + "/" + name;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!ParseCommandLine(argc, argv, &opt)) {
    return 0;
  }

  cv::Mat h_img = cv::imread(opt.input_path, cv::IMREAD_COLOR);
  if (h_img.empty()) {
    std::cout << "[INFO] No image at " << opt.input_path
              << ". Generating synthetic " << opt.synth_width << "x"
              << opt.synth_height << " benchmark image.\n";
    h_img = GenerateSyntheticTestImage(opt.synth_width, opt.synth_height);
    cv::imwrite("data/input_sample.png", h_img);
  }

  const int width = h_img.cols;
  const int height = h_img.rows;
  const int channels = h_img.channels();
  const size_t img_bytes =
      static_cast<size_t>(width) * height * channels * sizeof(unsigned char);
  const size_t gray_bytes =
      static_cast<size_t>(width) * height * sizeof(unsigned char);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "=== GPU Capstone: CUDA 2D Image Processing ===\n";
  std::cout << "Device: " << prop.name << " | SMs: " << prop.multiProcessorCount
            << "\n";
  std::cout << "Image: " << width << "x" << height << " (" << channels
            << " channels)\n";
  std::cout << "Iterations: " << opt.iterations << "\n\n";

  float h_gaussian[kFilterArea] = {
      1 / 273.f,  4 / 273.f,  7 / 273.f,  4 / 273.f, 1 / 273.f,
      4 / 273.f, 16 / 273.f, 26 / 273.f, 16 / 273.f, 4 / 273.f,
      7 / 273.f, 26 / 273.f, 41 / 273.f, 26 / 273.f, 7 / 273.f,
      4 / 273.f, 16 / 273.f, 26 / 273.f, 16 / 273.f, 4 / 273.f,
      1 / 273.f,  4 / 273.f,  7 / 273.f,  4 / 273.f, 1 / 273.f};
  CUDA_CHECK(cudaMemcpyToSymbol(d_const_filter, h_gaussian,
                                kFilterArea * sizeof(float)));

  cv::Mat h_cpu_out;
  const auto cpu_start = std::chrono::high_resolution_clock::now();
  Conv2dCpu(h_img, &h_cpu_out, h_gaussian);
  const auto cpu_end = std::chrono::high_resolution_clock::now();
  const double cpu_ms =
      std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
  cv::imwrite(JoinPath(opt.output_dir, "cpu_output.png"), h_cpu_out);

  unsigned char* d_in = nullptr;
  unsigned char* d_out_global = nullptr;
  unsigned char* d_out_shared = nullptr;
  unsigned char* d_out_sobel = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, img_bytes));
  CUDA_CHECK(cudaMalloc(&d_out_global, img_bytes));
  CUDA_CHECK(cudaMalloc(&d_out_shared, img_bytes));
  CUDA_CHECK(cudaMalloc(&d_out_sobel, gray_bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_img.data, img_bytes, cudaMemcpyHostToDevice));

  const dim3 block(kTileWidth, kTileWidth);
  const dim3 grid((width + kTileWidth - 1) / kTileWidth,
                  (height + kTileWidth - 1) / kTileWidth);

  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  Conv2dGlobalKernel<<<grid, block>>>(d_in, d_out_global, width, height,
                                      channels);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < opt.iterations; ++i) {
    Conv2dGlobalKernel<<<grid, block>>>(d_in, d_out_global, width, height,
                                        channels);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float gpu_global_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_global_ms, start, stop));
  gpu_global_ms /= static_cast<float>(opt.iterations);

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < opt.iterations; ++i) {
    Conv2dSharedKernel<<<grid, block>>>(d_in, d_out_shared, width, height,
                                        channels);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float gpu_shared_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_shared_ms, start, stop));
  gpu_shared_ms /= static_cast<float>(opt.iterations);

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < opt.iterations; ++i) {
    SobelEdgeKernel<<<grid, block>>>(d_out_shared, d_out_sobel, width, height,
                                     channels);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float gpu_sobel_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_sobel_ms, start, stop));
  gpu_sobel_ms /= static_cast<float>(opt.iterations);

  cv::Mat h_gpu_global(height, width, h_img.type());
  cv::Mat h_gpu_shared(height, width, h_img.type());
  cv::Mat h_gpu_sobel(height, width, CV_8UC1);
  CUDA_CHECK(cudaMemcpy(h_gpu_global.data, d_out_global, img_bytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_gpu_shared.data, d_out_shared, img_bytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_gpu_sobel.data, d_out_sobel, gray_bytes,
                        cudaMemcpyDeviceToHost));

  cv::imwrite(JoinPath(opt.output_dir, "gpu_global_output.png"), h_gpu_global);
  cv::imwrite(JoinPath(opt.output_dir, "gpu_shared_output.png"), h_gpu_shared);
  cv::imwrite(JoinPath(opt.output_dir, "sobel_edges.png"), h_gpu_sobel);

  const double max_diff = cv::norm(h_cpu_out, h_gpu_shared, cv::NORM_INF);
  std::cout << "CPU 2D Convolution Time:         " << cpu_ms << " ms\n";
  std::cout << "GPU Global+Constant Conv Time:   " << gpu_global_ms
            << " ms (Speedup: " << cpu_ms / gpu_global_ms << "x)\n";
  std::cout << "GPU Shared+Constant Conv Time:   " << gpu_shared_ms
            << " ms (Speedup: " << cpu_ms / gpu_shared_ms << "x)\n";
  std::cout << "GPU Sobel Edge Detection Time:   " << gpu_sobel_ms << " ms\n";
  std::cout << "Max Pixel Error (CPU vs Shared): " << max_diff
            << " (tolerance <= 1)\n";

  std::ofstream csv(JoinPath(opt.output_dir, "benchmark_results.csv"));
  csv << "Implementation,Width,Height,ExecutionTime_ms,Speedup_vs_CPU,"
         "MaxPixelError\n";
  csv << "CPU_SingleThread," << width << "," << height << "," << cpu_ms
      << ",1.0,0\n";
  csv << "GPU_Global_Constant," << width << "," << height << ","
      << gpu_global_ms << "," << (cpu_ms / gpu_global_ms) << "," << max_diff
      << "\n";
  csv << "GPU_Shared_Constant," << width << "," << height << ","
      << gpu_shared_ms << "," << (cpu_ms / gpu_shared_ms) << "," << max_diff
      << "\n";
  csv << "GPU_Sobel_Edge," << width << "," << height << "," << gpu_sobel_ms
      << ",N/A,0\n";

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out_global));
  CUDA_CHECK(cudaFree(d_out_shared));
  CUDA_CHECK(cudaFree(d_out_sobel));
  return 0;
}
