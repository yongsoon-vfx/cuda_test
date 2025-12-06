#ifndef KERNELS_H
#define KERNELS_H

// A simple C++ function declaration.
// No CUDA syntax here!
void launchAddOne(const int* gpuLUT, float* d_array, int n);

#endif
