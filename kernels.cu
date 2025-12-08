#include "kernels.h"
#include <cuda_runtime.h>
#include <stdio.h>

__device__ inline float4 operator+(const float4 &a, const float4 &b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ inline float4 operator-(const float4& a, const float4& b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ inline float4 operator*(const float4 &a,const float b){
    return make_float4(a.x *b, a.y *b, a.z*b , a.w * b );
}

__device__ inline float4 operator/(const float4 &a,const float b) {
    return make_float4(a.x / b, a.y /b, a.z /b , a.w / b );
}

__device__ inline float4 clamp(const float4 &f, float min, float max) {
    return make_float4(fmin(fmax(f.x,min),max),
                        fmin(fmax(f.y,min),max),
                        fmin(fmax(f.z,min),max),
                        fmin(fmax(f.w,min),max)
                        );
}

__device__ float mixbox_linear_to_srgb(float x)
{
    return (x >= 0.0031308) ? 1.055*pow(x, 1.0/2.4) - 0.055 : 12.92*x;
}

__device__ float mixbox_srgb_to_linear(float x)
{
    return (x >= 0.04045) ? pow((x + 0.055) / 1.055, 2.4) : x/12.92;
}

__device__ float4 mixbox_srgb_to_linear(float4 rgb)
{
    return make_float4(mixbox_srgb_to_linear(rgb.x),
                 mixbox_srgb_to_linear(rgb.y),
                 mixbox_srgb_to_linear(rgb.z),
                 0.0f);
}

__device__ float4 mixbox_linear_to_srgb(float4 rgb)
{
    return make_float4(mixbox_linear_to_srgb(rgb.x),
                 mixbox_linear_to_srgb(rgb.y),
                 mixbox_linear_to_srgb(rgb.z),
                 0.0f);
}

__device__ inline float4 mixbox_eval_polynomial(const float4 &c) {
    float c0 = c.x;
    float c1 = c.y;
    float c2 = c.z;
    float c3 = 1.0 - (c0 + c1 + c2);

    float c00 = c0 * c0;
    float c11 = c1 * c1;
    float c22 = c2 * c2;
    float c01 = c0 * c1;
    float c02 = c0 * c2;
    float c12 = c1 * c2;
    float c33 = c3 * c3;

    return make_float4(+0.07717053, +0.02826978, +0.24832992,0.0) * (c0*c00) +
           make_float4(+0.95912302, +0.80256528, +0.03561839,0.0) * (c1*c11) +
           make_float4(+0.74683774, +0.04868586, +0.00000000,0.0) * (c2*c22) +
           make_float4(+0.99518138, +0.99978149, +0.99704802,0.0) * (c3*c33) +
           make_float4(+0.04819146, +0.83363781, +0.32515377,0.0) * (c00*c1) +
           make_float4(-0.68146950, +1.46107803, +1.06980936,0.0) * (c01*c1) +
           make_float4(+0.27058419, -0.15324870, +1.98735057,0.0) * (c00*c2) +
           make_float4(+0.80478189, +0.67093710, +0.18424500,0.0) * (c02*c2) +
           make_float4(-0.35031003, +1.37855826, +3.68865000,0.0) * (c00*c3) +
           make_float4(+1.05128046, +1.97815239, +2.82989073,0.0) * (c0*c33) +
           make_float4(+3.21607125, +0.81270228, +1.03384539,0.0) * (c11*c2) +
           make_float4(+2.78893374, +0.41565549, -0.04487295,0.0) * (c1*c22) +
           make_float4(+3.02162577, +2.55374103, +0.32766114,0.0) * (c11*c3) +
           make_float4(+2.95124691, +2.81201112, +1.17578442,0.0) * (c1*c33) +
           make_float4(+2.82677043, +0.79933038, +1.81715262,0.0) * (c22*c3) +
           make_float4(+2.99691099, +1.22593053, +1.80653661,0.0) * (c2*c33) +
           make_float4(+1.87394106, +2.05027182, -0.29835996,0.0) * (c01*c2) +
           make_float4(+2.56609566, +7.03428198, +0.62575374,0.0) * (c01*c3) +
           make_float4(+4.08329484, -1.40408358, +2.14995522,0.0) * (c02*c3) +
           make_float4(+6.00078678, +2.55552042, +1.90739502,0.0) * (c12*c3);
}

struct mixbox_latent{
    float4 c, r;

    __device__ mixbox_latent():
        c(make_float4(0.f,0.f,0.f,0.f)),
        r(make_float4(0.f,0.f,0.f,0.f)){}


    __device__ mixbox_latent(const float4 a,const float4 b): c(a), r(b){}

    __device__ mixbox_latent operator+(const mixbox_latent &b) const{
        return {c + b.c, r + b.r};
    }

    __device__ mixbox_latent operator-(const mixbox_latent &b) const {
        return {c - b.c, c - b.r};
    }

    __device__ mixbox_latent operator*(float b) const {
        return {c * b,r*b};
    }

    __device__ mixbox_latent operator/(float b) const {
        return {c/b , r/b};
    }
};

__device__ inline mixbox_latent mixbox_rgb_to_latent(const float4 &rgba, const int *gpuLUT) {

    float4 _rgba = mixbox_linear_to_srgb(rgba);

    float x = _rgba.x * 63.0f;
    float y = _rgba.y * 63.0f;
    float z = _rgba.z * 63.0f;

    int ix = (int)floorf(x);
    int iy = (int)floorf(y);
    int iz = (int)floorf(z);

    float tx = x - ix;
    float ty = y - iy;
    float tz = z - iz;

    int xyz = (((ix + iy*64 + iz*64*64) & 0x3FFFF) * 3);
    float4 c  = make_float4(.0f,.0f,.0f,.0f);

    float w0 = (1.0f-tx)*(1.0f-ty)*(1.0f-tz); c.x += w0*gpuLUT[xyz+  160]; c.y += w0*gpuLUT[xyz+  161]; c.z += w0*gpuLUT[xyz+  162];
    float w1 = (    tx)*(1.0f-ty)*(1.0f-tz); c.x += w1*gpuLUT[xyz+  163]; c.y += w1*gpuLUT[xyz+  164]; c.z += w1*gpuLUT[xyz+  165];
    float w2 = (1.0f-tx)*(    ty)*(1.0f-tz); c.x += w2*gpuLUT[xyz+  352]; c.y += w2*gpuLUT[xyz+  353]; c.z += w2*gpuLUT[xyz+  354];
    float w3 = (    tx)*(    ty)*(1.0f-tz); c.x += w3*gpuLUT[xyz+  355]; c.y += w3*gpuLUT[xyz+  356]; c.z += w3*gpuLUT[xyz+  357];
    float w4 = (1.0f-tx)*(1.0f-ty)*(    tz); c.x += w4*gpuLUT[xyz+12448]; c.y += w4*gpuLUT[xyz+12449]; c.z += w4*gpuLUT[xyz+12450];
    float w5 = (    tx)*(1.0f-ty)*(    tz); c.x += w5*gpuLUT[xyz+12451]; c.y += w5*gpuLUT[xyz+12452]; c.z += w5*gpuLUT[xyz+12453];
    float w6 = (1.0f-tx)*(    ty)*(    tz); c.x += w6*gpuLUT[xyz+12640]; c.y += w6*gpuLUT[xyz+12641]; c.z += w6*gpuLUT[xyz+12642];
    float w7 = (    tx)*(    ty)*(    tz); c.x += w7*gpuLUT[xyz+12643]; c.y += w7*gpuLUT[xyz+12644]; c.z += w7*gpuLUT[xyz+12645];

    c = c / 255.0f;

    return {c, _rgba - mixbox_eval_polynomial(c)};
}
__device__ inline float4 mixbox_latent_to_rgb(mixbox_latent &latent) {
    float4 rgb = mixbox_eval_polynomial(latent.c) + latent.r;
    rgb = clamp(rgb,0.0f,1.0f);

    return mixbox_srgb_to_linear(rgb);
}


__device__ inline float4 mixbox_lerp(const float4 &basecolor, const float4 &mixcolor, const float mix, const int *gpuLUT) {
    const mixbox_latent base_latent = mixbox_rgb_to_latent(basecolor,gpuLUT) * (1.0f - mix);
    const mixbox_latent mix_latent = mixbox_rgb_to_latent(mixcolor,gpuLUT) * mix;
    mixbox_latent result_latent = base_latent + mix_latent;
    return mixbox_latent_to_rgb(result_latent);

    // return mixbox_latent_to_rgb(base_latent + mix_latent);
}


// The actual GPU Kernel
__global__ void addOneKernel(const int* __restrict__ gpuLUT, float* gpu_color_data, const int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float r = gpu_color_data[(idx * 3) + 0];
        float g = gpu_color_data[(idx * 3) + 1];
        float b = gpu_color_data[(idx * 3) + 2];

        float4 input_color = make_float4(r,g,b,1.0f);

        if (idx+1 <n) {
            float r2 = gpu_color_data[(idx +1 * 3) + 0];
            float g2 = gpu_color_data[(idx +1 * 3) + 1];
            float b2 = gpu_color_data[(idx +1 * 3) + 2];
            float4 mix_color = make_float4(r2,g2,b2,1.0f);
            float4 result_color = mixbox_lerp(input_color,mix_color,0.5f,gpuLUT);
            gpu_color_data[(idx * 3) + 0] = result_color.x;
            gpu_color_data[(idx * 3) + 1] = result_color.y;
            gpu_color_data[(idx * 3) + 2] = result_color.z;

            printf("GPU result: %f,%f,%f,%f,\n",result_color.x,result_color.y,result_color.z,result_color.w);
        }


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
