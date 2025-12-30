#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include "cuda_fp16.h"

#define TILE_WIDTH 16

__global__ void matmul_conv_fused(const float *mask, const float *input, float *output,
                                  int Batch, int Map_out, int Channel, int Height, int Width, int K)
{
    /*
    TODO: Modify this function to implement the fused unroll-matmul-permute kernel.
    
    Function parameter definitions:
    mask - convolution kernel
    input - input
    output - output
    Batch - batch_size (number of images in x)
    Map_out - number of output feature maps
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */

    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]

    int H_out = Height - K + 1;
    int W_out = Width - K + 1;
    int H_out_W_out = H_out * W_out;
    int K_K = K*K;

    int numARows = Map_out;
    int numSharedDim = Channel * K_K;
    int numBColumns = Batch * H_out_W_out;

    __shared__ __half tileA[TILE_WIDTH][TILE_WIDTH];
    __shared__ __half tileB[TILE_WIDTH][TILE_WIDTH];

    int by = blockIdx.y, bx = blockIdx.x, ty = threadIdx.y, tx = threadIdx.x;

    int row = by * TILE_WIDTH + ty, col = bx * TILE_WIDTH + tx;
    __half val = __float2half(0);

    int tileId_TW, aCol, bRow, b, hw, h_out, w_out, c, k, p, q;

    for (int tileId = 0; tileId < (numSharedDim - 1) / TILE_WIDTH + 1; ++tileId) {
        tileId_TW = tileId * TILE_WIDTH;
        aCol = tileId_TW + tx;
        if (row < numARows && aCol < numSharedDim) {
            tileA[ty][tx] = __float2half(mask[row * numSharedDim + aCol]);
        } else {
            tileA[ty][tx] = __float2half(0); // * do i even need this lol
        }
        bRow = tileId_TW + ty;
        if (col < numBColumns && bRow < numSharedDim) {
            b = col / H_out_W_out; // get batch index and output feature map positioning
            hw = col % H_out_W_out; // split into h_out and w_out
            h_out = hw / W_out;
            w_out = hw % W_out;

            c = bRow / K_K; // get channel and filter position
            k = bRow % K_K;
            p = k / K;
            q = k % K;
            
            tileB[ty][tx] = __float2half(in_4d(b, c, h_out + p, w_out + q));
        } else {
            tileB[ty][tx] = __float2half(0);
        }
        __syncthreads();

        // if row and col are within the bounds of the matmul result
        if (row < numARows && col < numBColumns) {
            for (int i = 0; i < TILE_WIDTH; ++i) {
                val = __hfma(tileA[ty][i], tileB[i][tx], val);
                // val += tileA[ty][i] * tileB[i][tx];
            }
        }
        __syncthreads();
    }

    if (row < numARows && col < numBColumns) {
        b = col / H_out_W_out;
        hw = col % H_out_W_out;
        // do the permutation
        output[b * Map_out * H_out_W_out + row * H_out_W_out + hw] = __half2float(val);
    }

    #undef in_4d
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Allocate memory and copy over the relevant data structures to the GPU

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.

    int output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    int input_size = Batch * Channel * Width * Height * sizeof(float);
    int mask_size = Map_out * Channel * K * K * sizeof(float);
    cudaMalloc((void **) device_output_ptr, output_size);
    cudaMalloc((void **) device_input_ptr, input_size);
    cudaMalloc((void **) device_mask_ptr, mask_size);

    cudaMemcpy(*device_input_ptr, host_input, input_size, cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr, host_mask, mask_size, cudaMemcpyHostToDevice);

    // Useful snippet for error checking
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
    //     exit(-1);
    // }

}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Set the kernel dimensions and call the fused kernel
    int H_out = Height - K + 1;
    int W_out = Width - K + 1;

    dim3 dimGrid(ceil(Batch * H_out * W_out / (float) TILE_WIDTH), ceil(Map_out / (float) TILE_WIDTH), 1);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);

    matmul_conv_fused<<<dimGrid, dimBlock>>>(device_mask, device_input, device_output, Batch, Map_out, Channel, Height, Width, K);
}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Copy the output back to host
    int output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    cudaMemcpy(host_output, device_output, output_size, cudaMemcpyDeviceToHost);

    // TODO: Free device memory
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