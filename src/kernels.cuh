#pragma once
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define FILTER_RADIUS 2
#define FILTER_DIAMETER (2 * FILTER_RADIUS + 1)
#define FILTER_AREA (FILTER_DIAMETER * FILTER_DIAMETER)
#define TILE_WIDTH 16

// Constant memory: 5x5 Gaussian weights are broadcast to every thread in a warp.
__constant__ float d_constFilter[FILTER_AREA];

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

__device__ inline float sampleGray(const unsigned char* input, int r, int c,
                                   int width, int height, int channels)
{
    r = min(max(r, 0), height - 1);
    c = min(max(c, 0), width - 1);
    int idx = (r * width + c) * channels;
    if (channels == 1) {
        return static_cast<float>(input[idx]);
    }
    // OpenCV stores BGR. ITU-R BT.601 luma: Y = 0.114 B + 0.587 G + 0.299 R
    return 0.114f * input[idx] + 0.587f * input[idx + 1] + 0.299f * input[idx + 2];
}

// Naive 2D convolution: each thread reads 25 neighbors from global memory.
// Filter taps come from constant memory.
__global__ void conv2dGlobalKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height, int channels)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= height || col >= width) return;

    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (int fy = -FILTER_RADIUS; fy <= FILTER_RADIUS; ++fy) {
            int r = min(max(row + fy, 0), height - 1);
            for (int fx = -FILTER_RADIUS; fx <= FILTER_RADIUS; ++fx) {
                int cl = min(max(col + fx, 0), width - 1);
                float weight = d_constFilter[(fy + FILTER_RADIUS) * FILTER_DIAMETER +
                                             (fx + FILTER_RADIUS)];
                sum += input[(r * width + cl) * channels + c] * weight;
            }
        }
        output[(row * width + col) * channels + c] =
            static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
    }
}

// Tiled 2D convolution: a 16x16 block cooperatively loads a 20x20 halo tile
// into shared memory, then each thread convolves from on-chip SRAM.
__global__ void conv2dSharedKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height, int channels)
{
    const int SHARED_DIM = TILE_WIDTH + 2 * FILTER_RADIUS;
    __shared__ float tile[SHARED_DIM][SHARED_DIM];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + tx;
    int row = blockIdx.y * TILE_WIDTH + ty;

    for (int c = 0; c < channels; ++c) {
        for (int dy = ty; dy < SHARED_DIM; dy += TILE_WIDTH) {
            int srcRow = min(max(blockIdx.y * TILE_WIDTH + dy - FILTER_RADIUS, 0),
                             height - 1);
            for (int dx = tx; dx < SHARED_DIM; dx += TILE_WIDTH) {
                int srcCol = min(max(blockIdx.x * TILE_WIDTH + dx - FILTER_RADIUS, 0),
                                 width - 1);
                tile[dy][dx] =
                    static_cast<float>(input[(srcRow * width + srcCol) * channels + c]);
            }
        }
        __syncthreads();

        if (row < height && col < width) {
            float sum = 0.0f;
            for (int fy = 0; fy < FILTER_DIAMETER; ++fy) {
                for (int fx = 0; fx < FILTER_DIAMETER; ++fx) {
                    sum += tile[ty + fy][tx + fx] * d_constFilter[fy * FILTER_DIAMETER + fx];
                }
            }
            output[(row * width + col) * channels + c] =
                static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
        }
        __syncthreads();
    }
}

// Sobel gradient magnitude. Runs on device memory after Gaussian blur,
// so there is no extra host round-trip between pipeline stages.
__global__ void sobelEdgeKernel(const unsigned char* __restrict__ input,
                                unsigned char* __restrict__ output,
                                int width, int height, int channels)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= height || col >= width) return;

    float gx = -sampleGray(input, row - 1, col - 1, width, height, channels) +
                sampleGray(input, row - 1, col + 1, width, height, channels) -
                2.0f * sampleGray(input, row, col - 1, width, height, channels) +
                2.0f * sampleGray(input, row, col + 1, width, height, channels) -
                sampleGray(input, row + 1, col - 1, width, height, channels) +
                sampleGray(input, row + 1, col + 1, width, height, channels);

    float gy = -sampleGray(input, row - 1, col - 1, width, height, channels) -
                2.0f * sampleGray(input, row - 1, col, width, height, channels) -
                sampleGray(input, row - 1, col + 1, width, height, channels) +
                sampleGray(input, row + 1, col - 1, width, height, channels) +
                2.0f * sampleGray(input, row + 1, col, width, height, channels) +
                sampleGray(input, row + 1, col + 1, width, height, channels);

    float mag = sqrtf(gx * gx + gy * gy);
    output[row * width + col] = static_cast<unsigned char>(min(max(mag, 0.0f), 255.0f));
}
