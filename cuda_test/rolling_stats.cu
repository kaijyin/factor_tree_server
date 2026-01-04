#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// CUDA核函数：滚动窗口均值计算
__global__ void rollingMeanCUDA(const float* data, float* result, int n, int window) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - window + 1) {
        float sum = 0.0f;
        for (int i = 0; i < window; ++i) {
            sum += data[idx + i];
        }
        result[idx] = sum / window;
    }
}

// CUDA核函数：滚动窗口标准差计算
__global__ void rollingStdCUDA(const float* data, float* result, int n, int window) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - window + 1) {
        // 计算均值
        float mean = 0.0f;
        for (int i = 0; i < window; ++i) {
            mean += data[idx + i];
        }
        mean /= window;

        // 计算方差
        float variance = 0.0f;
        for (int i = 0; i < window; ++i) {
            float diff = data[idx + i] - mean;
            variance += diff * diff;
        }
        result[idx] = sqrtf(variance / window);
    }
}

// CPU版本：滚动窗口均值
void rollingMeanCPU(const float* data, float* result, int n, int window) {
    for (int i = 0; i < n - window + 1; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < window; ++j) {
            sum += data[i + j];
        }
        result[i] = sum / window;
    }
}

// CPU版本：滚动窗口标准差
void rollingStdCPU(const float* data, float* result, int n, int window) {
    for (int i = 0; i < n - window + 1; ++i) {
        float mean = 0.0f;
        for (int j = 0; j < window; ++j) {
            mean += data[i + j];
        }
        mean /= window;

        float variance = 0.0f;
        for (int j = 0; j < window; ++j) {
            float diff = data[i + j] - mean;
            variance += diff * diff;
        }
        result[i] = sqrtf(variance / window);
    }
}

// 生成时间序列数据
void generateTimeSeries(float* data, int n) {
    srand(42);
    float value = 100.0f;
    for (int i = 0; i < n; ++i) {
        // 随机游走
        value += ((float)(rand() % 200) - 100.0f) / 100.0f;
        data[i] = value;
    }
}

// 验证结果
bool verifyResult(const float* CPU, const float* GPU, int size, float epsilon = 1e-4) {
    for (int i = 0; i < size; ++i) {
        if (fabs(CPU[i] - GPU[i]) > epsilon) {
            printf("Mismatch at index %d: CPU = %f, GPU = %f\n", i, CPU[i], GPU[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int data_sizes[] = {10000, 100000, 1000000, 10000000};
    int windows[] = {20, 60, 120};
    int num_tests = sizeof(data_sizes) / sizeof(data_sizes[0]);

    printf("====================================================\n");
    printf("  时间序列滚动统计性能对比：CUDA vs CPU\n");
    printf("====================================================\n\n");

    for (int test = 0; test < num_tests; ++test) {
        int n = data_sizes[test];
        size_t bytes = n * sizeof(float);

        printf("测试数据大小: %d 个数据点 (%.2f MB)\n", n, (float)bytes / (1024 * 1024));

        // 分配内存
        float* h_data = (float*)malloc(bytes);
        float* h_result_cpu = (float*)malloc(bytes);
        float* h_result_gpu = (float*)malloc(bytes);

        // 生成时间序列数据
        generateTimeSeries(h_data, n);

        for (int w = 0; w < 3; ++w) {
            int window = windows[w];
            int result_size = n - window + 1;

            printf("  窗口大小: %d\n", window);

            // CPU版本 - 滚动均值
            clock_t start = clock();
            rollingMeanCPU(h_data, h_result_cpu, n, window);
            clock_t end = clock();
            double cpu_time_mean = ((double)(end - start)) / CLOCKS_PER_SEC;

            // GPU版本 - 滚动均值
            float *d_data, *d_result;
            cudaMalloc(&d_data, bytes);
            cudaMalloc(&d_result, bytes);
            cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);

            int threadsPerBlock = 256;
            int blocksPerGrid = (result_size + threadsPerBlock - 1) / threadsPerBlock;

            // 预热
            rollingMeanCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_result, n, window);
            cudaDeviceSynchronize();

            start = clock();
            rollingMeanCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_result, n, window);
            cudaDeviceSynchronize();
            end = clock();
            double gpu_time_mean = ((double)(end - start)) / CLOCKS_PER_SEC;

            cudaMemcpy(h_result_gpu, d_result, bytes, cudaMemcpyDeviceToHost);
            verifyResult(h_result_cpu, h_result_gpu, result_size);

            printf("    [滚动均值] CPU: %.4f秒, GPU: %.4f秒, 加速比: %.2fx\n",
                   cpu_time_mean, gpu_time_mean, cpu_time_mean / gpu_time_mean);

            // CPU版本 - 滚动标准差
            start = clock();
            rollingStdCPU(h_data, h_result_cpu, n, window);
            end = clock();
            double cpu_time_std = ((double)(end - start)) / CLOCKS_PER_SEC;

            // GPU版本 - 滚动标准差
            rollingStdCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_result, n, window);
            cudaDeviceSynchronize();

            start = clock();
            rollingStdCUDA<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_result, n, window);
            cudaDeviceSynchronize();
            end = clock();
            double gpu_time_std = ((double)(end - start)) / CLOCKS_PER_SEC;

            cudaMemcpy(h_result_gpu, d_result, bytes, cudaMemcpyDeviceToHost);
            verifyResult(h_result_cpu, h_result_gpu, result_size);

            printf("    [滚动标准差] CPU: %.4f秒, GPU: %.4f秒, 加速比: %.2fx\n",
                   cpu_time_std, gpu_time_std, cpu_time_std / gpu_time_std);
            printf("\n");

            cudaFree(d_data);
            cudaFree(d_result);
        }

        free(h_data);
        free(h_result_cpu);
        free(h_result_gpu);
    }

    printf("====================================================\n");
    printf("  测试完成！\n");
    printf("====================================================\n");

    return 0;
}
