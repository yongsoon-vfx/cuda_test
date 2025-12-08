#include <iostream>
#include <vector>

#include <cuda_runtime.h> // We still need this for cudaMalloc/cudaMemcpy,
#include "kernels.h"      // unless you wrap those too (which is common!)
#include "lut.h"
#include <cstdlib>
#include <ctime>
#include "dep/mixbox.h"

struct Color
{
    float r, g, b;
};

Color generate_random_color(int seed) {
    std::srand(std::time(0) + seed);

    auto random_float = []() -> float {
        return static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
    };

    Color resultcolor;
    resultcolor.r = random_float();
    resultcolor.g = random_float();
    resultcolor.b = random_float();
    return resultcolor;
}



int main()
{
    std::cout << "Starting..." << std::endl;

    int number_of_points = 4;
    Color *pointcolors = new Color[number_of_points];
    size_t pointcolor_size = number_of_points * sizeof(Color);

    for (int i = 0; i < number_of_points; i++)
    {
        std::cout << "Point: " << i << std::endl;
        pointcolors[i] = generate_random_color(i);
        std::cout << "Color [" << pointcolors[i].r << " " << pointcolors[i].g << " " << pointcolors[i].b << "]" << std::endl;


        std::cout << std::endl;


    };
    for (int i = 0; i < number_of_points - 1; i++) {
        float r,g,b;

        mixbox_lerp_linear_float(pointcolors[i].r,pointcolors[i].g,pointcolors[i].b,
        pointcolors[i+1].r,pointcolors[i+1].g,pointcolors[i+1].b,0.5f,
        &r, &g, &b
        ); // I don't know why it actually doesnt add up, i can verify my gpu code is correct
        // from the output from python (pymixbox)

        std::cout << "r: " << r << ", g: " << g << ", b: " << b << std::endl;
    }


    float *color_data = new float[number_of_points * 3];
    for (int i = 0; i < number_of_points; i++)
    {
        color_data[(i * 3) + 0] = pointcolors[i].r;
        color_data[(i * 3) + 1] = pointcolors[i].g;
        color_data[(i * 3) + 2] = pointcolors[i].b;
    };

    // std::cout << "Point data:     ";
    // for (int i = 0; i < 300; i++)
    //     std::cout
    //         << color_data[i] << " ";
    // std::cout << std::endl;

    float *gpu_color_data;
    cudaMalloc(&gpu_color_data, pointcolor_size);
    cudaMemcpy(gpu_color_data, color_data, pointcolor_size, cudaMemcpyHostToDevice);

    int *gpuLUT;
    cudaMalloc(&gpuLUT, lut_bytes);
    cudaMemcpy(gpuLUT, lut, lut_bytes, cudaMemcpyHostToDevice);

    // CALL THE WRAPPER, NOT THE KERNEL
    launchAddOne(gpuLUT, gpu_color_data, number_of_points );

    cudaMemcpy(color_data, gpu_color_data, pointcolor_size, cudaMemcpyDeviceToHost);
    // std::cout << "Result:   " << std::endl;
    for (int i = 0; i < number_of_points; i++) {
        Color result_color;
        result_color.r = color_data[(i * 3) + 0];
        result_color.g = color_data[(i * 3) + 1];
        result_color.b = color_data[(i * 3) + 2];

        // std::cout << "Color [" << result_color.r << " " << result_color.g << " " << result_color.b << "]" << std::endl;
    }
    std::cout << std::endl;

    // std::cout << "LUT:   ";
    // for (int i = 0; i < 5; i++)
    //     std::cout << lut[i] << " ";
    // std::cout << std::endl;

    cudaFree(gpu_color_data);
    cudaFree(gpuLUT);
    delete[] color_data;
    delete[] pointcolors;
    // ... memcpy D2H ...
    // ... cleanup ...

    std::cout << "End" << std::endl;
    return 0;
}
