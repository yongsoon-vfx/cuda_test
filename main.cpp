#include <iostream>
#include <vector>
// We still need this for cudaMalloc/cudaMemcpy,
// unless you wrap those too (which is common!)
#include <cuda_runtime.h>
#include "kernels.h"
#include "lut.h"

struct Color
{
    float r, g, b;
};

int main()
{
    std::cout << "Starting..." << std::endl;

    int number_of_points = 100;
    Color pointcolors[100];
    size_t pointcolor_size = number_of_points * sizeof(Color);

    for (int i = 0; i < number_of_points; i++)
    {
        pointcolors[i].r = i;
        pointcolors[i].g = i;
        pointcolors[i].b = i;
    };

    float *color_data = new float[number_of_points * 3];
    for (int i = 0; i < number_of_points; i++)
    {
        color_data[(i * 3) + 0] = pointcolors[i].r;
        color_data[(i * 3) + 1] = pointcolors[i].g;
        color_data[(i * 3) + 2] = pointcolors[i].b;
    };

    std::cout << "Point data:     ";
    for (int i = 0; i < 300; i++)
        std::cout
            << color_data[i] << " ";
    std::cout << std::endl;

    float *gpu_color_data;
    cudaMalloc(&gpu_color_data, pointcolor_size);
    // ... memcpy H2D ...
    cudaMemcpy(gpu_color_data, color_data, pointcolor_size, cudaMemcpyHostToDevice);
    int *gpuLUT;
    cudaMalloc(&gpuLUT, lut_bytes);
    cudaMemcpy(gpuLUT, lut, lut_bytes, cudaMemcpyHostToDevice);

    // CALL THE WRAPPER, NOT THE KERNEL
    launchAddOne(gpuLUT, gpu_color_data, number_of_points);

    cudaMemcpy(color_data, gpu_color_data, pointcolor_size, cudaMemcpyDeviceToHost);
    std::cout << "Result:   ";
    for (int i = 0; i < 100; i++)
        std::cout << color_data[i] << " ";
    std::cout << std::endl;

    // std::cout << "LUT:   ";
    // for (int i = 0; i < 5; i++)
    //     std::cout << lut[i] << " ";
    // std::cout << std::endl;

    cudaFree(gpu_color_data);
    cudaFree(gpuLUT);
    delete[] color_data;
    // ... memcpy D2H ...
    // ... cleanup ...

    std::cout << "End" << std::endl;
    return 0;
}
