#include <cmath>
#include <iostream>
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

float *pinned_host_input;
float *pinned_host_mask;
float *pinned_host_output;

__global__ void matrix_unrolling_kernel(const float *input, float *output,
                                        const int Batch, const int Channel,
                                        const int Height, const int Width,
                                        const int K, const int chunk, const int start) {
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

    if (t < chunk * Channel * W_unroll) {
        // * get this thread's batch idx
        int b = t/(Channel*W_unroll);
        
        // * get this thread's channel idx
        int c = (t/W_unroll) % Channel;
        
        // * convert thread idx to column idx for below computation
        int s = t%W_unroll;

        // * (per channel) get 2d starting indices for the K*K filter
        int h_out = s/W_out;
        int w_out = s%H_out;

        // * linearized index for height
        int h_unroll = h_out * W_out + w_out;
        
        // * set appropriate buffer based on thread's current channel
        int w_base = c * K * K;

        // * loop thru K*K (mask size) elements
        for (int p = 0; p < K; ++p) {
            for (int q = 0; q < K; ++q) {
                // * create linearized index for storing 4d input
                int w_unroll = w_base + p * K + q;
                
                // * Batch*H_out*W_out*w_unroll represents the row index of the output "2d" array
                // * we need total num batches times output size to get the length of the row
                // * then multiply by w_unroll to get the amount we add to reach the desired row

                // * b*H_out*W_out is the buffer we add to get which batch we're writing to
                // * adding this value incremends the index by b * (size of a single batch)

                // * h_unroll determines the column we're storing at

                // * overall, we get the current row, shift over to the current batch, and then shift to the column we want
                output[Batch*H_out*W_out*w_unroll + (b + start)*H_out*W_out + h_unroll] = in_4d(b + start, c, h_out+p, w_out+q);
            }
        }
    }


    #undef in_4d
}

__global__ void matrixMultiplySharedOffset(const float *A, const float *B, float *C,
                                     int numARows, int numAColumns,
                                     int numBRows, int numBColumns,
                                     int numCRows, int numCColumns,
                                     int offset)
{
    __shared__ float tileA[MATMUL_TILE_WIDTH][MATMUL_TILE_WIDTH];
    __shared__ float tileB[MATMUL_TILE_WIDTH][MATMUL_TILE_WIDTH];

    int by = blockIdx.y, bx = blockIdx.x, ty = threadIdx.y, tx = threadIdx.x;

    int row = by * MATMUL_TILE_WIDTH + ty, col = bx * MATMUL_TILE_WIDTH + tx;
    float val = 0;

    for (int tileId = 0; tileId < (numAColumns - 1) / MATMUL_TILE_WIDTH + 1; tileId++) {
        if (row < numARows && tileId * MATMUL_TILE_WIDTH + tx < numAColumns) {
            tileA[ty][tx] = A[(size_t) row * numAColumns + tileId * MATMUL_TILE_WIDTH + tx];
        } else {
            tileA[ty][tx] = 0;
        }
        if (col < numBColumns && tileId * MATMUL_TILE_WIDTH + ty < numBRows) {
            tileB[ty][tx] = B[((size_t) tileId * MATMUL_TILE_WIDTH + ty) * numBColumns + col + offset];
        } else {
            tileB[ty][tx] = 0;
        }
        __syncthreads();

        if (row < numCRows && col < numCColumns) {
            for (int i = 0; i < MATMUL_TILE_WIDTH; i++) {
                val += tileA[ty][i] * tileB[i][tx];
            }
        }
        __syncthreads();
    }

    if (row < numCRows && col < numCColumns) {
        C[row * numCColumns + col + offset] = val;
    }
}


// Permutes the matmul result.
// The output feature map after matmul is of shape Map_out x Batch x Height_out x Width_out,
// and we need to permute it into Batch x Map_out x Height_out x Width_out.
// You don't need to modify this kernel.
__global__ void matrix_permute_kernel(const float *input, float *output, int Map_out,
                                      int Batch, int image_size, int offset) {
    int b = blockIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < image_size) {
        int batch_idx = b + offset;
        for (int m = 0; m < Map_out; m++) {
            if (batch_idx < Batch) {
                output[batch_idx * Map_out * image_size + m * image_size + x] = input[m * Batch * image_size + batch_idx * image_size + x];
            }
        }
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Allocate memory and copy over the relevant data structures to the GPU

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.
    
    size_t output_size = Batch * Map_out * (Height-K+1) * (Width-K+1);
    size_t input_size = Batch * Channel * Width * Height;
    size_t mask_size = Map_out * Channel * K * K;

    cudaCheck(cudaMalloc((void **) device_output_ptr, output_size * sizeof(float)));
    cudaCheck(cudaMalloc((void **) device_input_ptr, input_size * sizeof(float)));
    cudaCheck(cudaMalloc((void **) device_mask_ptr, mask_size * sizeof(float)));

    cudaCheck(cudaMallocHost((void **) &pinned_host_output, output_size * sizeof(float)));
    cudaCheck(cudaMallocHost((void **) &pinned_host_input, input_size * sizeof(float)));
    cudaCheck(cudaMallocHost((void **) &pinned_host_mask, mask_size * sizeof(float)));

    memcpy(pinned_host_input, host_input, input_size * sizeof(float));
    memcpy(pinned_host_mask, host_mask, mask_size * sizeof(float));
    memset(pinned_host_output, 0, output_size * sizeof(float));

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
    
    // * allocate intermediate memory for unrolling and matmul kernels
    float *unrolled_matrix;  // Pointer to device memory for storing the unrolled matrix
    float *matmul_output;    // Pointer to device memory for storing the result of matrix multiplication
    cudaCheck(cudaMalloc((void**)&unrolled_matrix, (size_t) Height_unrolled * Width_unrolled * sizeof(float)));
    cudaCheck(cudaMalloc((void**)&matmul_output, (Batch * Map_out * Height_out * Width_out) * sizeof(float)));

    const int num_streams = 16;
    cudaStream_t streams[num_streams];
    for (int i = 0; i < num_streams; ++i) {
        cudaCheck(cudaStreamCreate(&streams[i]));
    }
    
    int chunk_size = ceil(Batch / (float)num_streams);

    for (int i = 0; i < num_streams; ++i) {
        cudaStream_t stream = streams[i];

        int current_batch_start = i * chunk_size;
        int current_batch_size = min(chunk_size, Batch - current_batch_start);
        if (current_batch_size <= 0) continue;

        size_t input_offset = current_batch_start * Channel * Width * Height;
        size_t input_chunk_size = current_batch_size * Channel * Width * Height;
        
        cudaCheck(cudaMemcpyAsync(
            (void *)(device_input + input_offset),
            pinned_host_input + input_offset,
            input_chunk_size * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ));
        
        if (i == 0) {
            cudaCheck(cudaMemcpyAsync(
                (void *)device_mask,
                pinned_host_mask,
                Map_out * Channel * K * K * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
        }

        size_t num_threads = current_batch_size * Channel * Width_out * Height_out;
        size_t num_blocks = ceil(num_threads / (float)MAX_NUM_THREADS);
        matrix_unrolling_kernel<<<num_blocks, MAX_NUM_THREADS, 0, stream>>>(
            device_input,
            unrolled_matrix,
            Batch, Channel, Height, Width, K, current_batch_size, current_batch_start
        );
        
        dim3 matmul_grid_dim(
            ceil(Width_out * Height_out * current_batch_size / (float)MATMUL_TILE_WIDTH),
            ceil(Map_out / float(MATMUL_TILE_WIDTH)),
            1
        );
        dim3 matmul_block_dim(MATMUL_TILE_WIDTH, MATMUL_TILE_WIDTH, 1);
        matrixMultiplySharedOffset<<<matmul_grid_dim, matmul_block_dim, 0, stream>>>(
            device_mask,
            unrolled_matrix,
            matmul_output,
            Map_out,
            Channel * K * K,
            Channel * K * K,
            Height_out * Width_out * Batch,
            Map_out,
            Height_out * Width_out * Batch,
            Width_out * Height_out * current_batch_start
        );
        
        dim3 permute_grid_dim(
            ceil(Height_out * Width_out / (float)PERMUTE_BLOCK_SIZE),
            current_batch_size,
            1
        );
        matrix_permute_kernel<<<permute_grid_dim, PERMUTE_BLOCK_SIZE, 0, stream>>>(
            matmul_output,
            device_output,
            Map_out,
            Batch,
            Height_out * Width_out,
            current_batch_start
        );

        size_t output_offset = current_batch_start * Map_out * Height_out * Width_out;
        size_t output_chunk_size = current_batch_size * Map_out * Height_out * Width_out;
        cudaCheck(cudaMemcpyAsync(
            pinned_host_output + output_offset,
            device_output + output_offset,
            output_chunk_size * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ));
    }
    
    for (int i = 0; i < num_streams; ++i) {
        cudaStreamSynchronize(streams[i]);
    }
    for (int i = 0; i < num_streams; ++i) {
        cudaStreamDestroy(streams[i]);
    }
    
    cudaFree(matmul_output);
    cudaFree(unrolled_matrix);
}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    memcpy(host_output, pinned_host_output, Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float));

    // Free device memory
    cudaFree(device_output);
    cudaFree(device_input);
    cudaFree(device_mask);

    cudaFreeHost(pinned_host_output);
    cudaFreeHost(pinned_host_input);
    cudaFreeHost(pinned_host_mask);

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