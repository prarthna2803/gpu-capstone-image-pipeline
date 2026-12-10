#ifndef GPU_CAPSTONE_SRC_KERNELS_CUH_
#define GPU_CAPSTONE_SRC_KERNELS_CUH_

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// 5x5 Gaussian: radius 2. Tile is 16x16 so the shared-memory halo is 20x20.
constexpr int kFilterRadius = 2;
constexpr int kFilterDiameter = 2 * kFilterRadius + 1;
constexpr int kFilterArea = kFilterDiameter * kFilterDiameter;
constexpr int kTileWidth = 16;
constexpr int kSharedDim = kTileWidth + 2 * kFilterRadius;

// Broadcast the Gaussian taps to every thread in a warp.
__constant__ float d_const_filter[kFilterArea];

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    const cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(err));                                       \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

// OpenCV stores BGR. ITU-R BT.601 luma: Y = 0.114B + 0.587G + 0.299R.
__device__ inline float SampleGray(const unsigned char* input, int r, int c,
                                   int width, int height, int channels) {
  r = min(max(r, 0), height - 1);
  c = min(max(c, 0), width - 1);
  const int idx = (r * width + c) * channels;
  if (channels == 1) {
    return static_cast<float>(input[idx]);
  }
  return 0.114f * input[idx] + 0.587f * input[idx + 1] +
         0.299f * input[idx + 2];
}

// Each thread reads 25 neighbors from global memory. Taps come from constant
// memory.
__global__ void Conv2dGlobalKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height, int channels) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= height || col >= width) {
    return;
  }

  for (int ch = 0; ch < channels; ++ch) {
    float sum = 0.0f;
    for (int fy = -kFilterRadius; fy <= kFilterRadius; ++fy) {
      const int rr = min(max(row + fy, 0), height - 1);
      for (int fx = -kFilterRadius; fx <= kFilterRadius; ++fx) {
        const int cc = min(max(col + fx, 0), width - 1);
        const float weight =
            d_const_filter[(fy + kFilterRadius) * kFilterDiameter +
                           (fx + kFilterRadius)];
        sum += input[(rr * width + cc) * channels + ch] * weight;
      }
    }
    output[(row * width + col) * channels + ch] =
        static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
  }
}

// A 16x16 block cooperatively loads a 20x20 halo tile into shared memory,
// then each thread convolves from on-chip SRAM.
__global__ void Conv2dSharedKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height, int channels) {
  __shared__ float tile[kSharedDim][kSharedDim];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col = blockIdx.x * kTileWidth + tx;
  const int row = blockIdx.y * kTileWidth + ty;

  for (int ch = 0; ch < channels; ++ch) {
    for (int dy = ty; dy < kSharedDim; dy += kTileWidth) {
      const int src_row =
          min(max(blockIdx.y * kTileWidth + dy - kFilterRadius, 0),
              height - 1);
      for (int dx = tx; dx < kSharedDim; dx += kTileWidth) {
        const int src_col =
            min(max(blockIdx.x * kTileWidth + dx - kFilterRadius, 0),
                width - 1);
        tile[dy][dx] = static_cast<float>(
            input[(src_row * width + src_col) * channels + ch]);
      }
    }
    __syncthreads();

    if (row < height && col < width) {
      float sum = 0.0f;
      for (int fy = 0; fy < kFilterDiameter; ++fy) {
        for (int fx = 0; fx < kFilterDiameter; ++fx) {
          sum += tile[ty + fy][tx + fx] *
                 d_const_filter[fy * kFilterDiameter + fx];
        }
      }
      output[(row * width + col) * channels + ch] =
          static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
    }
    __syncthreads();
  }
}

// Sobel magnitude on the blurred device buffer. No extra host round-trip.
__global__ void SobelEdgeKernel(const unsigned char* __restrict__ input,
                                unsigned char* __restrict__ output, int width,
                                int height, int channels) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= height || col >= width) {
    return;
  }

  const float gx =
      -SampleGray(input, row - 1, col - 1, width, height, channels) +
      SampleGray(input, row - 1, col + 1, width, height, channels) -
      2.0f * SampleGray(input, row, col - 1, width, height, channels) +
      2.0f * SampleGray(input, row, col + 1, width, height, channels) -
      SampleGray(input, row + 1, col - 1, width, height, channels) +
      SampleGray(input, row + 1, col + 1, width, height, channels);

  const float gy =
      -SampleGray(input, row - 1, col - 1, width, height, channels) -
      2.0f * SampleGray(input, row - 1, col, width, height, channels) -
      SampleGray(input, row - 1, col + 1, width, height, channels) +
      SampleGray(input, row + 1, col - 1, width, height, channels) +
      2.0f * SampleGray(input, row + 1, col, width, height, channels) +
      SampleGray(input, row + 1, col + 1, width, height, channels);

  const float mag = sqrtf(gx * gx + gy * gy);
  output[row * width + col] =
      static_cast<unsigned char>(min(max(mag, 0.0f), 255.0f));
}

#endif  // GPU_CAPSTONE_SRC_KERNELS_CUH_
