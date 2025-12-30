#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"

#define TILE_WIDTH 16

__global__ void conv_forward_kernel(float *output, const float *input, const float *mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    /*
    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    Batch - batch_size (number of images in x)
    Map_out - number of output feature maps
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */

    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    int W_grid = Width_out / TILE_WIDTH;
    if (Width_out % TILE_WIDTH != 0) ++W_grid;

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (Map_out * Height_out * Width_out) + (i2) * (Height_out * Width_out) + (i1) * (Width_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (Channel * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here

    int n, m, h0, w0, h_base, w_base, h, w;
    // int in_tile_width = TILE_WIDTH+K-1;
    // extern __shared__ float shmem[];
    // float* in_shared = &shmem[0];
    // float* mask_shared = &shmem[in_tile_width * in_tile_width];
    n = blockIdx.x;
    m = blockIdx.y;
    h0 = threadIdx.x;
    w0 = threadIdx.y;
    h_base = (blockIdx.z / W_grid) * TILE_WIDTH;
    w_base = (blockIdx.z % W_grid) * TILE_WIDTH;
    h = h_base + h0;
    w = w_base + w0;

    float acc = 0.0f;
    if (h < Height_out && w < Width_out) {

        for (int c = 0; c < Channel; ++c) {
            for (int p = 0; p < K; ++p) {
                for (int q = 0; q < K; ++q) {
                    acc += in_4d(n, c, h+p, w+q) * mask_4d(m, c, p, q);
                }
            }
            // failed attempt at doing shared memory
            
            // load mask into shared memory
            // if ((h0 < K) && (w0 < K)) {
            //     mask_shared[K * h0 + w0] = mask_4d(m, c, h0, w0);
            // }
            // __syncthreads();
    
            // load input tile into shared memory
            // if (h < Height_out && w < Width_out) { // only load if h and w correspond to valid output pixel
            //     for (int i = h0; i < in_tile_width; i += TILE_WIDTH) {
            //         for (int j = w0; j < in_tile_width; j += TILE_WIDTH) {
            //             int h_idx = i + h_base;
            //             int w_idx = j + w_base;
            //             if ((i < Height) && (j < Width)) {
            //                 in_shared[in_tile_width * h_idx + w_idx] = in_4d(n, c, h_idx, w_idx);
            //             }
            //         }
            //     }
            // }
            // __syncthreads();
    
            // compute convolution
            // if (h < Height_out && w < Width_out) {
            //     for (int p = 0; p < K; p++) {
            //         for (int q = 0; q < K; q++) {
            //             acc += in_shared[in_tile_width * (h+p) + (w+q)] * mask_shared[K * p + q];
            //         }
            //     }
            // }
            // __syncthreads();
        }
        if (h < Height_out && w < Width_out) {
            out_4d(n, m, h, w) = acc;
        }
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

	
__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Allocate memory and copy over the relevant data structures to the GPU

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.
    size_t output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    size_t input_size = Batch * Channel * Width * Height * sizeof(float);
    size_t mask_size = Map_out * Channel * K * K * sizeof(float);
    cudaMalloc((void **) device_output_ptr, output_size);
    cudaMalloc((void **) device_input_ptr, input_size);
    cudaMalloc((void **) device_mask_ptr, mask_size);

    cudaMemcpy(*device_input_ptr, host_input, input_size, cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr, host_mask, mask_size, cudaMemcpyHostToDevice);

    // Useful snippet for error checking
    cudaError_t error = cudaGetLastError();
    if(error != cudaSuccess)
    {
        std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
        exit(-1);
    }

}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Set the kernel dimensions and call the kernel
    int W_out = Width-K+1;
    int H_out = Height-K+1;
    int W_grid = ceil(W_out/(float)TILE_WIDTH); // NEED FLOAT TO DO CEIL BRO
    int H_grid = ceil(H_out/(float)TILE_WIDTH);
    int Z = H_grid * W_grid;
    dim3 dimGrid(Batch, Map_out, Z);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);

    // printf("Batch: %d, Map_out: %d, Channel: %d, Height: %d, Width: %d, K: %d\n", Batch, Map_out, Channel, Height, Width, K);
    
    size_t shmem_size = sizeof(float) * ((TILE_WIDTH+K-1)*(TILE_WIDTH+K-1)+K*K);
    conv_forward_kernel<<<dimGrid, dimBlock, shmem_size>>>(device_output, device_input, device_mask, Batch, Map_out, Channel, Height, Width, K);
}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // Copy the output back to host
    size_t output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    cudaMemcpy(host_output, device_output, output_size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(device_output);
    cudaFree(device_input);
    cudaFree(device_mask);

}


__host__ void GPUInterface::get_device_properties()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for(int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        std::cout<<"Device "<<dev<<" name: "<<deviceProp.name<<std::endl;
        std::cout<<"Computational capabilities: "<<deviceProp.major<<"."<<deviceProp.minor<<std::endl;
        std::cout<<"Max Global memory size: "<<deviceProp.totalGlobalMem<<std::endl;
        std::cout<<"Max Constant memory size: "<<deviceProp.totalConstMem<<std::endl;
        std::cout<<"Max Shared memory size per block: "<<deviceProp.sharedMemPerBlock<<std::endl;
        std::cout<<"Max threads per block: "<<deviceProp.maxThreadsPerBlock<<std::endl;
        std::cout<<"Max block dimensions: "<<deviceProp.maxThreadsDim[0]<<" x, "<<deviceProp.maxThreadsDim[1]<<" y, "<<deviceProp.maxThreadsDim[2]<<" z"<<std::endl;
        std::cout<<"Max grid dimensions: "<<deviceProp.maxGridSize[0]<<" x, "<<deviceProp.maxGridSize[1]<<" y, "<<deviceProp.maxGridSize[2]<<" z"<<std::endl;
        std::cout<<"Warp Size: "<<deviceProp.warpSize<<std::endl;
    }
}