#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"

#define TILE_WIDTH 16

#include <mma.h>
using namespace nvcuda;

// * the only dimensions supported by TF32
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 8;

__device__ __host__ void matPrint(float *mat, int rows, int cols, int true_rows, int true_cols) {
    printf("[");
    for (int i = 0; i < rows; ++i) {
        printf("[");
        for (int j = 0; j < cols; ++j) {
            printf("%f", mat[i * true_cols + j]);
            if (j < cols-1) printf(", ");
        }
        printf("]");
        if (i < rows-1) printf(",\n");
    }
    printf("]\n");
}

__global__ void matmul_conv_fused_1(const float *mask, const float *input, float *output,
                                  int Batch, int Map_out, int Channel, int Height, int Width, int K)
{
    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]

    int H_out = Height - K + 1;
    int W_out = Width - K + 1;
    int H_out_W_out = H_out * W_out;
    int K_K = K*K;

    int numARows = Map_out;
    int numSharedDim = Channel * K_K;
    int numBColumns = Batch * H_out_W_out;

    __shared__ float tileA[TILE_WIDTH][TILE_WIDTH / 2];
    __shared__ float tileB[TILE_WIDTH / 2][TILE_WIDTH];
    __shared__ float tileC[TILE_WIDTH][TILE_WIDTH];

    // * set leading dimensions
    int lda = 8;
    int ldb = 16;
    int ldc = 16;

    // * declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    int stride = TILE_WIDTH / 2;
    int by = blockIdx.y, bx = blockIdx.x, t = threadIdx.x;
    int ty_A = t / 2, tx_A = (t % 2) * 4;
    int ty_B = t / 4, tx_B = (t % 4) * 4;
    int row_A = by * stride + ty_A;
    int col_B = bx * TILE_WIDTH + tx_B;

    // TODO: unroll this
    for (int tileId = 0; tileId < (numSharedDim - 1) / stride + 1; ++tileId) {
        if (row_A < numARows && tileId * stride + tx_A + 3 < numSharedDim) {
            tileA[ty_A][tx_A] = mask[tileId * stride + ty_A * numSharedDim + tx_A];
            tileA[ty_A][tx_A + 1] = mask[tileId * stride + ty_A * numSharedDim + tx_A + 1];
            tileA[ty_A][tx_A + 2] = mask[tileId * stride + ty_A * numSharedDim + tx_A + 2];
            tileA[ty_A][tx_A + 3] = mask[tileId * stride + ty_A * numSharedDim + tx_A + 3];
        } else if (row_A < numARows && tileId * stride + tx_A < numSharedDim) {
            tileA[ty_A][tx_A] = mask[tileId * stride + ty_A * numSharedDim + tx_A];
            
            // TODO: unroll this
            for (int inc = 1; inc <= 3; ++inc) {
                if (tileId * stride + tx_A + inc < numSharedDim)
                    tileA[ty_A][tx_A + inc] = mask[tileId * stride + ty_A * numSharedDim + tx_A + inc];
                else
                    tileA[ty_A][tx_A + inc] = 0;
            }
        } else {
            tileA[ty_A][tx_A] = 0;
            tileA[ty_A][tx_A + 1] = 0;
            tileA[ty_A][tx_A + 2] = 0;
            tileA[ty_A][tx_A + 3] = 0;
        }
        if (tileId * stride + ty_B < numSharedDim && col_B + 3 < numBColumns) {
            // * get channel
            int c = (tileId * stride + ty_B) / K_K;
            
            // * get position in conv
            int k = (tileId * stride + ty_B) % K_K;
            
            // * split pos into 2D coords
            int p = k / K;
            int q = k % K;
            
            int b = col_B / H_out_W_out, b1 = (col_B+1) / H_out_W_out, b2 = (col_B+2) / H_out_W_out, b3 = (col_B+3) / H_out_W_out; // * get batch
            int hw = col_B % H_out_W_out, hw1 = (col_B+1) % H_out_W_out, hw2 = (col_B+2) % H_out_W_out, hw3 = (col_B+3) % H_out_W_out; // * get local pos
            int h = hw / W_out, h1 = hw1 / W_out, h2 = hw2 / W_out, h3 = hw3 / W_out; // * get hw split
            int w = hw % W_out, w1 = hw1 % W_out, w2 = hw2 % W_out, w3 = hw3 % W_out;

            tileB[ty_B][tx_B] = in_4d(b, c, h + p, w + q);
            tileB[ty_B][tx_B + 1] = in_4d(b1, c, h1 + p, w1 + q);
            tileB[ty_B][tx_B + 2] = in_4d(b2, c, h2 + p, w2 + q);
            tileB[ty_B][tx_B + 3] = in_4d(b3, c, h3 + p, w3 + q);
        } else if (tileId * stride + ty_B < numSharedDim && col_B < numBColumns) {
            int c = (tileId * stride + ty_B) / K_K;
            int k = (tileId * stride + ty_B) % K_K;
            int p = k / K;
            int q = k % K;
            
            int b = col_B / H_out_W_out, b1 = (col_B+1) / H_out_W_out, b2 = (col_B+2) / H_out_W_out, b3 = (col_B+3) / H_out_W_out; // * get batch
            int hw = col_B % H_out_W_out, hw1 = (col_B+1) % H_out_W_out, hw2 = (col_B+2) % H_out_W_out, hw3 = (col_B+3) % H_out_W_out; // * get local pos
            int h = hw / W_out, h1 = hw1 / W_out, h2 = hw2 / W_out, h3 = hw3 / W_out; // * get hw split
            int w = hw % W_out, w1 = hw1 % W_out, w2 = hw2 % W_out, w3 = hw3 % W_out;
            
            int bs[4] = {b,b1,b2,b3}, hs[4] = {h,h1,h2,h3}, ws[4] = {w,w1,w2,w3};

            tileB[ty_B][tx_B] = in_4d(b, c, h + p, w + q);
            
            // TODO: unroll this
            for (int inc = 1; inc <= 3; ++inc) {
                if (col_B + inc < numBColumns)
                    tileB[ty_B][tx_B + inc] = in_4d(bs[inc], c, hs[inc] + p, ws[inc] + q);
                else
                    tileB[ty_B][tx_B + inc] = 0;
            }
        } else {
            tileB[ty_B][tx_B] = 0;
            tileB[ty_B][tx_B + 1] = 0;
            tileB[ty_B][tx_B + 2] = 0;
            tileB[ty_B][tx_B + 3] = 0;
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, (float *)tileA, lda);
        wmma::load_matrix_sync(b_frag, (float *)tileB, ldb);

        // TODO: unroll this
        for (int i = 0; i < a_frag.num_elements; ++i) {
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
            b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
        }

        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync((float *)tileC, acc_frag, ldc, wmma::mem_row_major);

    int col_C = bx * TILE_WIDTH + (t % 2) * 8;
    if (row_A < numARows && col_B < numBColumns) {
        // TODO: unroll this
        for (int inc = 0; inc <= 7; ++inc) {
            int b = (col_C + inc) / H_out_W_out;
            int hw = (col_C + inc) % H_out_W_out;
            
            // * do the permutation
            output[b * Map_out * H_out_W_out + row_A * H_out_W_out + hw] = tileC[ty_A][(t % 2) * 8 + inc];
        }
    }

    #undef in_4d
}

__global__ void matmul_conv_fused_2(const float *mask, const float *input, float *output,
                                  int Batch, int Map_out, int Channel, int Height, int Width, int K)
{
    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]

    int H_out = Height - K + 1;
    int W_out = Width - K + 1;
    int H_out_W_out = H_out * W_out;
    int K_K = K*K;

    int numARows = Map_out;
    int numSharedDim = Channel * K_K;
    int numBColumns = Batch * H_out_W_out;

    __shared__ float tileA[TILE_WIDTH * 2][TILE_WIDTH / 2];
    __shared__ float tileB[TILE_WIDTH][TILE_WIDTH];
    __shared__ float tileC[TILE_WIDTH * 2][TILE_WIDTH];

    // * set leading dimensions
    int lda = 8;
    int ldb = 16;
    int ldc = 16;

    // * declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    int stride = TILE_WIDTH / 2;
    int by = blockIdx.y, bx = blockIdx.x, t = threadIdx.x, y = threadIdx.y, y_dim = blockDim.y;
    int ty_A = t / 2, tx_A = (t % 2) * 4;
    int ty_B = t / 4, tx_B = (t % 4) * 4;
    int row_A = by * stride + ty_A;
    int col_B = bx * TILE_WIDTH + tx_B;

    int c, k, p, q;
    int b, b1, b2, b3;
    int hw, hw1, hw2, hw3;
    int h, h1, h2, h3;
    int w, w1, w2, w3;
    int bs[4], hs[4], ws[4];
    
    int num_tiles = (numSharedDim - 1) / TILE_WIDTH + 1;
    int off_A = y * TILE_WIDTH;
    int off_B = y * stride;

#pragma unroll
    for (int tileId = 0; tileId < num_tiles; ++tileId) {
        if (row_A < numARows && (y_dim * tileId + y) * stride + tx_A + 3 < numSharedDim) {
            tileA[ty_A + off_A][tx_A] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A];
            tileA[ty_A + off_A][tx_A + 1] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A + 1];
            tileA[ty_A + off_A][tx_A + 2] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A + 2];
            tileA[ty_A + off_A][tx_A + 3] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A + 3];
        } else if (row_A < numARows && (y_dim * tileId + y) * stride + tx_A < numSharedDim) {
            tileA[ty_A + off_A][tx_A] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A];
            
#pragma unroll
            for (int inc = 1; inc <= 3; ++inc) {
                if ((y_dim * tileId + y) * stride + tx_A + inc < numSharedDim)
                    tileA[ty_A + off_A][tx_A + inc] = mask[(y_dim * tileId + y) * stride + ty_A * numSharedDim + tx_A + inc];
                else
                    tileA[ty_A + off_A][tx_A + inc] = 0;
            }
        } else {
            tileA[ty_A + off_A][tx_A] = 0;
            tileA[ty_A + off_A][tx_A + 1] = 0;
            tileA[ty_A + off_A][tx_A + 2] = 0;
            tileA[ty_A + off_A][tx_A + 3] = 0;
        }
        if (y_dim * tileId * stride + ty_B + off_B < numSharedDim && col_B + 3 < numBColumns) {
            // * get channel
            c = (y_dim * tileId * stride + ty_B + off_B) / K_K; 

            // * get position in conv
            k = (y_dim * tileId * stride + ty_B + off_B) % K_K;
            
            // * split pos into 2D coords
            p = k / K;
            q = k % K;
            
            b = col_B / H_out_W_out, b1 = (col_B + 1) / H_out_W_out, b2 = (col_B + 2) / H_out_W_out, b3 = (col_B + 3) / H_out_W_out; // * get batch
            hw = col_B % H_out_W_out, hw1 = (col_B + 1) % H_out_W_out, hw2 = (col_B + 2) % H_out_W_out, hw3 = (col_B + 3) % H_out_W_out; // * get local pos
            h = hw / W_out, h1 = hw1 / W_out, h2 = hw2 / W_out, h3 = hw3 / W_out; // * get hw split
            w = hw % W_out, w1 = hw1 % W_out, w2 = hw2 % W_out, w3 = hw3 % W_out;

            tileB[ty_B + off_B][tx_B] = in_4d(b, c, h + p, w + q);
            tileB[ty_B + off_B][tx_B + 1] = in_4d(b1, c, h1 + p, w1 + q);
            tileB[ty_B + off_B][tx_B + 2] = in_4d(b2, c, h2 + p, w2 + q);
            tileB[ty_B + off_B][tx_B + 3] = in_4d(b3, c, h3 + p, w3 + q);
        } else if (y_dim * tileId * stride + ty_B + off_B < numSharedDim && col_B < numBColumns) {
            c = (y_dim * tileId * stride + ty_B + off_B) / K_K;
            k = (y_dim * tileId * stride + ty_B + off_B) % K_K;
            p = k / K;
            q = k % K;
            
            b = col_B / H_out_W_out, b1 = (col_B + 1) / H_out_W_out, b2 = (col_B + 2) / H_out_W_out, b3 = (col_B + 3) / H_out_W_out; // * get batch
            hw = col_B % H_out_W_out, hw1 = (col_B + 1) % H_out_W_out, hw2 = (col_B + 2) % H_out_W_out, hw3 = (col_B + 3) % H_out_W_out; // * get local pos
            h = hw / W_out, h1 = hw1 / W_out, h2 = hw2 / W_out, h3 = hw3 / W_out; // * get hw split
            w = hw % W_out, w1 = hw1 % W_out, w2 = hw2 % W_out, w3 = hw3 % W_out;
            
            bs[0] = b;
            bs[1] = b1;
            bs[2] = b2;
            bs[3] = b3;

            hs[0] = h;
            hs[1] = h1;
            hs[2] = h2;
            hs[3] = h3;

            ws[0] = w;
            ws[1] = w1;
            ws[2] = w2;
            ws[3] = w3;

            tileB[ty_B + off_B][tx_B] = in_4d(b, c, h + p, w + q);
            
#pragma unroll
            for (int inc = 1; inc <= 3; ++inc) {
                if (col_B + inc < numBColumns)
                    tileB[ty_B + off_B][tx_B + inc] = in_4d(bs[inc], c, hs[inc] + p, ws[inc] + q);
                else
                    tileB[ty_B + off_B][tx_B + inc] = 0;
            }
        } else {
            tileB[ty_B + off_B][tx_B] = 0;
            tileB[ty_B + off_B][tx_B + 1] = 0;
            tileB[ty_B + off_B][tx_B + 2] = 0;
            tileB[ty_B + off_B][tx_B + 3] = 0;
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, (float *)tileA + WMMA_M * WMMA_K * y, lda);
        wmma::load_matrix_sync(b_frag, (float *)tileB + WMMA_K * WMMA_N * y, ldb);

#pragma unroll
        for (int i = 0; i < a_frag.num_elements; ++i) {
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
            b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
        }

        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync((float *)tileC + WMMA_M * WMMA_N * y, acc_frag, ldc, wmma::mem_row_major);

    __syncthreads();

    int row_C = by * TILE_WIDTH + ty_B;
    if (row_C < numARows && col_B < numBColumns) {
#pragma unroll
        for (int inc = 0; inc <= 3; ++inc) {
            b = (col_B + inc) / H_out_W_out;
            hw = (col_B + inc) % H_out_W_out;
            
            // * do the permutation
            output[b * Map_out * H_out_W_out + (row_C + off_B) * H_out_W_out + hw] = tileC[ty_B + off_B][tx_B + inc] + tileC[ty_B + off_B + TILE_WIDTH][tx_B + inc];
        }
    }

    #undef in_4d
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    int input_size = Batch * Channel * Width * Height * sizeof(float);
    int mask_size = Map_out * Channel * K * K * sizeof(float);
    cudaMalloc((void **) device_output_ptr, output_size);
    cudaMalloc((void **) device_input_ptr, input_size);
    cudaMalloc((void **) device_mask_ptr, mask_size);

    cudaMemcpy(*device_input_ptr, host_input, input_size, cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr, host_mask, mask_size, cudaMemcpyHostToDevice);
}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int H_out = Height - K + 1;
    int W_out = Width - K + 1;

    dim3 dimGrid(ceil(Batch * H_out * W_out / (float) TILE_WIDTH), ceil(Map_out / (float) TILE_WIDTH), 1);
    dim3 dimBlock(32, 1, 1);
    
    printf("dimGrid: (%d, %d, %d)\n", dimGrid.x, dimGrid.y, dimGrid.z);

    if (dimGrid.x > 1000000) {
        matmul_conv_fused_1<<<dimGrid, dimBlock>>>(device_mask, device_input, device_output, Batch, Map_out, Channel, Height, Width, K);
    } else {
        dimBlock.y = 2;
        matmul_conv_fused_2<<<dimGrid, dimBlock>>>(device_mask, device_input, device_output, Batch, Map_out, Channel, Height, Width, K);
    }
}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int output_size = Batch * Map_out * (Height-K+1) * (Width-K+1) * sizeof(float);
    cudaMemcpy(host_output, device_output, output_size, cudaMemcpyDeviceToHost);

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