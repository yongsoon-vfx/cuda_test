#include "kernels.h"
#include <cuda_runtime.h>

class mixbox_latent{
public:
    float4 basecolor, mixcolor;

    __host__ __device__ mixbox_latent(): (float4)make_float4(1.0,1.0,1.0,1.0)





}




// The actual GPU Kernel
__global__ void addOneKernel(const int* __restrict__ gpuLUT, float* gpu_color_data, const int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        gpu_color_data[idx] += (float)1.0;
    }
}

// The Wrapper Function (The Bridge)
// This function is compiled by nvcc, so it understands <<< >>>
void launchAddOne(const int *gpuLUT, float* gpu_color_data, int n) {
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;

    addOneKernel<<<gridSize, blockSize>>>(gpuLUT, gpu_color_data, n);

    // Check for launch errors immediately
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        // Handle error...
    }
}
