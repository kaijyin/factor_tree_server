#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// CUDA核函数：矩阵乘法（优化版本，使用共享内存）
__global__ void matrixMulCUDA(const float* A, const float* B, float* C, int width) {
    // 计算全局索引
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 矩阵分块大小
    const int TILE_SIZE = 16;

    // 当前元素在C矩阵中的索引
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    // 共享内存用于缓存A和B的子块
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    // 分块计算矩阵乘法
    for (int t = 0; t < (width + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        // 加载数据到共享内存
        if (row < width && t * TILE_SIZE + tx < width) {
            As[ty][tx] = A[row * width + t * TILE_SIZE + tx];
        } else {
            As[ty][tx] = 0.0f;
        }

        if (col < width && t * TILE_SIZE + ty < width) {
            Bs[ty][tx] = B[(t * TILE_SIZE + ty) * width + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        // 同步确保所有线程完成加载
        __syncthreads();

        // 计算当前子块的乘积
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        // 同步确保所有线程完成计算
        __syncthreads();
    }

    // 写回结果
    if (row < width && col < width) {
        C[row * width + col] = sum;
    }
}

// CPU版本：矩阵乘法（朴素实现）
void matrixMulCPU(const float* A, const float* B, float* C, int width) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < width; ++k) {
                sum += A[i * width + k] * B[k * width + j];
            }
            C[i * width + j] = sum;
        }
    }
}

// 初始化矩阵
void initMatrix(float* matrix, int size, float value) {
    for (int i = 0; i < size; ++i) {
        matrix[i] = value + (float)(rand() % 100) / 100.0f;
    }
}

// 验证结果（使用相对误差以更好地处理大数值）
bool verifyResult(const float* CPU, const float* GPU, int size, float epsilon = 1e-3) {
    for (int i = 0; i < size; ++i) {
        float abs_error = fabs(CPU[i] - GPU[i]);
        float rel_error = abs_error / (fabs(CPU[i]) + 1e-6f);
        // 使用绝对误差或相对误差（取较大者）
        if (abs_error > epsilon && rel_error > epsilon) {
            printf("Mismatch at index %d: CPU = %f, GPU = %f (abs_err=%.6f, rel_err=%.6f)\n",
                   i, CPU[i], GPU[i], abs_error, rel_error);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    // 设置矩阵大小（可调整）
    int matrix_sizes[] = {512, 1024, 2048};
    int num_tests = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

    printf("====================================================\n");
    printf("  矩阵乘法性能对比：CUDA vs CPU\n");
    printf("====================================================\n\n");

    for (int test = 0; test < num_tests; ++test) {
        int width = matrix_sizes[test];
        int size = width * width;
        size_t bytes = size * sizeof(float);

        printf("测试矩阵大小: %dx%d (%.2f MB)\n", width, width, (float)bytes / (1024 * 1024));

        // 分配主机内存
        float* h_A = (float*)malloc(bytes);
        float* h_B = (float*)malloc(bytes);
        float* h_C_CPU = (float*)malloc(bytes);
        float* h_C_GPU = (float*)malloc(bytes);

        // 初始化矩阵
        srand(42);
        initMatrix(h_A, size, 1.0f);
        initMatrix(h_B, size, 2.0f);

        // CPU版本测试
        printf("  [CPU] 执行中...\n");
        clock_t start = clock();
        matrixMulCPU(h_A, h_B, h_C_CPU, width);
        clock_t end = clock();
        double cpu_time = ((double)(end - start)) / CLOCKS_PER_SEC;
        printf("  [CPU] 耗时: %.4f 秒\n", cpu_time);

        // GPU版本测试
        float *d_A, *d_B, *d_C;

        // 分配GPU内存
        cudaMalloc(&d_A, bytes);
        cudaMalloc(&d_B, bytes);
        cudaMalloc(&d_C, bytes);

        // 拷贝数据到GPU
        cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

        // 设置CUDA核函数参数
        const int TILE_SIZE = 16;
        dim3 dimBlock(TILE_SIZE, TILE_SIZE);
        dim3 dimGrid((width + TILE_SIZE - 1) / TILE_SIZE, (width + TILE_SIZE - 1) / TILE_SIZE);

        // 预热GPU
        matrixMulCUDA<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, width);
        cudaDeviceSynchronize();

        // 正式测试GPU
        printf("  [GPU] 执行中...\n");
        start = clock();
        matrixMulCUDA<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, width);
        cudaDeviceSynchronize();
        end = clock();
        double gpu_time = ((double)(end - start)) / CLOCKS_PER_SEC;
        printf("  [GPU] 耗时: %.4f 秒\n", gpu_time);

        // 拷贝结果回主机
        cudaMemcpy(h_C_GPU, d_C, bytes, cudaMemcpyDeviceToHost);

        // 验证结果
        if (verifyResult(h_C_CPU, h_C_GPU, size)) {
            printf("  [验证] 结果正确！\n");
        } else {
            printf("  [验证] 结果不匹配！\n");
        }

        // 计算加速比
        double speedup = cpu_time / gpu_time;
        double gflops_cpu = (2.0 * width * width * width) / (cpu_time * 1e9);
        double gflops_gpu = (2.0 * width * width * width) / (gpu_time * 1e9);

        printf("  [性能] 加速比: %.2fx\n", speedup);
        printf("  [性能] CPU性能: %.2f GFLOPS\n", gflops_cpu);
        printf("  [性能] GPU性能: %.2f GFLOPS\n", gflops_gpu);
        printf("\n");

        // 释放内存
        free(h_A);
        free(h_B);
        free(h_C_CPU);
        free(h_C_GPU);
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }

    printf("====================================================\n");
    printf("  测试完成！\n");
    printf("====================================================\n");

    return 0;
}
