#include <cmath>
#include <iostream>
#include <cublas_v2.h>
#include "gpu-new-forward.h"
#include "matmul.h"

#define PERMUTE_BLOCK_SIZE 256
#define MAX_NUM_THREADS 1024

#define cudaCheck(call) {                                           \
    cudaError_t err = (call);                                       \
    if (err != cudaSuccess) {                                       \
        fprintf(stderr, "CUDA error in %s at line %d: %s\n",        \
                __FILE__, __LINE__, cudaGetErrorString(err));       \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
}

#define cublasErrCheck(stat) { cublasErrCheck_((stat), __FILE__, __LINE__); }
void cublasErrCheck_(cublasStatus_t stat, const char *file, int line) {
    if (stat != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS Error: %d %s %d\n", stat, file, line);
    }
}

__global__ void matrix_unrolling_kernel(const float *input, float *output,
                                        const int Batch, const int Channel,
                                        const int Height, const int Width,
                                        const int K) {
    /*
    Modify this function to implement the input matrix unrolling kernel.

    Function paramter definitions:
    input - input
    output - output
    Batch - batch_size (number of images in x)
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */
    // const int Height_out = Height - K + 1;
    // const int Width_out = Width - K + 1;

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)

    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]

    // TODO: Insert your input matrix unrolling kernel code here
    size_t t = blockIdx.x * MAX_NUM_THREADS + threadIdx.x;
    size_t H_out = Height - K + 1;
    size_t W_out = Width - K + 1;
    size_t W_unroll = H_out*W_out;

    if (t < Batch * Channel * W_unroll) {
        // * get this thread's batch idx
        size_t b = t/(Channel*W_unroll);
        
        // * get this thread's channel idx
        size_t c = (t/W_unroll) % Channel;
        
        // * convert thread idx to column idx for below computation
        size_t s = t%W_unroll;

        // * (per channel) get 2d starting indices for the K*K filter
        size_t h_out = s/W_out;
        size_t w_out = s%H_out;

        // * linearized index for height
        size_t h_unroll = h_out * W_out + w_out;
        
        // * set appropriate buffer based on thread's current channel
        size_t w_base = c * K * K;

        // * loop thru K*K (mask size) elements
        for (size_t p = 0; p < K; ++p) {
            for (size_t q = 0; q < K; ++q) {
                // * create linearized index for storing 4d input
                size_t w_unroll = w_base + p * K + q;
                
                // * Batch*H_out*W_out*w_unroll represents the row index of the output "2d" array
                // * we need total num batches times output size to get the length of the row
                // * then multiply by w_unroll to get the amount we add to reach the desired row

                // * b*H_out*W_out is the buffer we add to get which batch we're writing to
                // * adding this value incremends the index by b * (size of a single batch)

                // * h_unroll determines the column we're storing at

                // * overall, we get the current row, shift over to the current batch, and then shift to the column we want
                output[Batch*H_out*W_out*w_unroll + b*H_out*W_out + h_unroll] = in_4d(b, c, h_out+p, w_out+q);
            }
        }
    }


    #undef in_4d
}


// Permutes the matmul result.
// The output feature map after matmul is of shape Map_out x Batch x Height_out x Width_out,
// and we need to permute it into Batch x Map_out x Height_out x Width_out.
// You don't need to modify this kernel.
__global__ void matrix_permute_kernel(const float *input, float *output, int Map_out,
                                      int Batch, int image_size) {
    int b = blockIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < image_size) {
        for (int m = 0; m < Map_out; m++) {
            output[b * Map_out * image_size + m * image_size + x] =
                    input[m * Batch * image_size + b * image_size + x];
        }
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Allocate memory and copy over the relevant data structures to the GPU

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
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
    //     exit(-1);
    // }

}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    const int Height_unrolled = Channel * K * K;
    const int Width_unrolled = Batch * Height_out * Width_out;

    float *unrolled_matrix;  // Pointer to device memory for storing the unrolled matrix
    float *matmul_output;    // Pointer to device memory for storing the result of matrix multiplication
    cudaMalloc((void**)&unrolled_matrix, (size_t) Height_unrolled * Width_unrolled * sizeof(float));
    cudaMalloc((void**)&matmul_output, (Batch * Map_out * Height_out * Width_out) * sizeof(float));

    // TODO: Set the kernel dimensions and call the matrix unrolling kernel.
    size_t H_out = Height - K + 1;
    size_t W_out = Width - K + 1;
    size_t num_threads = Batch * Channel * H_out * W_out;
    size_t num_blocks = ceil(float(num_threads) / MAX_NUM_THREADS);
    matrix_unrolling_kernel<<<num_blocks, MAX_NUM_THREADS>>>(device_input, unrolled_matrix, Batch, Channel, Height, Width, K);

    // Matrix multiplication and permutation. Do not modify.
    // Multiply the mask with the unrolled matrix
    float alpha = 1.0f;
    float beta = 0.0f;

    cublasHandle_t cublasHandle;
    cublasErrCheck(cublasCreate(&cublasHandle));
    cublasErrCheck(cublasSgemm(cublasHandle,
        CUBLAS_OP_N, CUBLAS_OP_N, 
        Batch*H_out*W_out, Map_out, Channel*K*K,
        &alpha,
        unrolled_matrix, Batch*H_out*W_out,
        device_mask, Channel*K*K,
        &beta, 
        matmul_output, Batch*H_out*W_out));

    // Permute the result of matrix multiplication
    const int out_image_size = Height_out * Width_out;
    dim3 permute_kernel_grid_dim((out_image_size - 1) / PERMUTE_BLOCK_SIZE + 1, Batch, 1);
    matrix_permute_kernel<<<permute_kernel_grid_dim, PERMUTE_BLOCK_SIZE>>>(
        matmul_output, device_output, Map_out, Batch, out_image_size
    );

    cudaFree(matmul_output);
    cudaFree(unrolled_matrix);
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