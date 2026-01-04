#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// CUDA随机数生成（简化的线性同余生成器）
__device__ float cudaRand(unsigned int* seed) {
    unsigned int a = 1664525;
    unsigned int c = 1013904223;
    *seed = a * (*seed) + c;
    return (float)(*seed) / (float)UINT_MAX;
}

// CUDA核函数：蒙特卡洛期权定价（欧式看涨期权）
__global__ void monteCarloOptionCUDA(float* call_prices, unsigned int seed,
                                      float S, float K, float r, float sigma,
                                      float T, int num_simulations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_simulations) {
        unsigned int local_seed = seed + idx;

        // 几何布朗运动模拟
        float drift = (r - 0.5f * sigma * sigma) * T;
        float diffusion = sigma * sqrtf(T);

        float Z;
        // Box-Muller变换生成正态分布随机数
        float u1 = cudaRand(&local_seed);
        float u2 = cudaRand(&local_seed);
        Z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);

        float ST = S * expf(drift + diffusion * Z);

        // 计算期权收益
        float payoff = fmaxf(ST - K, 0.0f);
        call_prices[idx] = payoff * expf(-r * T);
    }
}

// CPU版本：蒙特卡洛期权定价
void monteCarloOptionCPU(float* call_prices, float S, float K, float r,
                         float sigma, float T, int num_simulations) {
    srand(42);

    for (int i = 0; i < num_simulations; ++i) {
        float drift = (r - 0.5f * sigma * sigma) * T;
        float diffusion = sigma * sqrtf(T);

        // Box-Muller变换
        float u1 = (float)rand() / (float)RAND_MAX;
        float u2 = (float)rand() / (float)RAND_MAX;
        float Z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);

        float ST = S * expf(drift + diffusion * Z);

        float payoff = fmaxf(ST - K, 0.0f);
        call_prices[i] = payoff * expf(-r * T);
    }
}

// 计算均值和标准差
void statistics(const float* data, int n, float* mean, float* stddev) {
    *mean = 0.0f;
    for (int i = 0; i < n; ++i) {
        *mean += data[i];
    }
    *mean /= n;

    *stddev = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = data[i] - *mean;
        *stddev += diff * diff;
    }
    *stddev = sqrtf(*stddev / n);
}

int main(int argc, char** argv) {
    // 期权参数
    float S = 100.0f;      // 标的资产价格
    float K = 100.0f;      // 执行价格
    float r = 0.05f;       // 无风险利率
    float sigma = 0.2f;    // 波动率
    float T = 1.0f;        // 到期时间（年）

    int sim_sizes[] = {100000, 1000000, 10000000, 100000000};
    int num_tests = sizeof(sim_sizes) / sizeof(sim_sizes[0]);

    printf("====================================================\n");
    printf("  蒙特卡洛期权定价性能对比：CUDA vs CPU\n");
    printf("====================================================\n");
    printf("  期权参数:\n");
    printf("    标的资产价格: $%.2f\n", S);
    printf("    执行价格: $%.2f\n", K);
    printf("    无风险利率: %.2f%%\n", r * 100);
    printf("    波动率: %.2f%%\n", sigma * 100);
    printf("    到期时间: %.1f年\n", T);
    printf("====================================================\n\n");

    for (int test = 0; test < num_tests; ++test) {
        int num_simulations = sim_sizes[test];
        size_t bytes = num_simulations * sizeof(float);

        printf("模拟次数: %d (%.2f MB)\n", num_simulations, (float)bytes / (1024 * 1024));

        // 分配内存
        float* h_prices_cpu = (float*)malloc(bytes);
        float* h_prices_gpu = (float*)malloc(bytes);

        // CPU版本
        printf("  [CPU] 执行中...\n");
        clock_t start = clock();
        monteCarloOptionCPU(h_prices_cpu, S, K, r, sigma, T, num_simulations);
        clock_t end = clock();
        double cpu_time = ((double)(end - start)) / CLOCKS_PER_SEC;
        printf("  [CPU] 耗时: %.4f 秒\n", cpu_time);

        float cpu_mean, cpu_std;
        statistics(h_prices_cpu, num_simulations, &cpu_mean, &cpu_std);
        printf("  [CPU] 期权价格: $%.4f ± $%.4f (95%% CI: $%.4f - $%.4f)\n",
               cpu_mean, cpu_std,
               cpu_mean - 1.96f * cpu_std / sqrtf((float)num_simulations),
               cpu_mean + 1.96f * cpu_std / sqrtf((float)num_simulations));

        // GPU版本
        float *d_prices;
        cudaMalloc(&d_prices, bytes);

        int threadsPerBlock = 256;
        int blocksPerGrid = (num_simulations + threadsPerBlock - 1) / threadsPerBlock;

        // 预热
        monteCarloOptionCUDA<<<blocksPerGrid, threadsPerBlock>>>(
            d_prices, 42, S, K, r, sigma, T, num_simulations);
        cudaDeviceSynchronize();

        printf("  [GPU] 执行中...\n");
        start = clock();
        monteCarloOptionCUDA<<<blocksPerGrid, threadsPerBlock>>>(
            d_prices, 42, S, K, r, sigma, T, num_simulations);
        cudaDeviceSynchronize();
        end = clock();
        double gpu_time = ((double)(end - start)) / CLOCKS_PER_SEC;
        printf("  [GPU] 耗时: %.4f 秒\n", gpu_time);

        cudaMemcpy(h_prices_gpu, d_prices, bytes, cudaMemcpyDeviceToHost);

        float gpu_mean, gpu_std;
        statistics(h_prices_gpu, num_simulations, &gpu_mean, &gpu_std);
        printf("  [GPU] 期权价格: $%.4f ± $%.4f (95%% CI: $%.4f - $%.4f)\n",
               gpu_mean, gpu_std,
               gpu_mean - 1.96f * gpu_std / sqrtf((float)num_simulations),
               gpu_mean + 1.96f * gpu_std / sqrtf((float)num_simulations));

        // 计算加速比
        double speedup = cpu_time / gpu_time;
        printf("  [性能] 加速比: %.2fx\n", speedup);
        printf("  [性能] 模拟速度: CPU %.2f M/s, GPU %.2f M/s\n",
               num_simulations / cpu_time / 1e6,
               num_simulations / gpu_time / 1e6);
        printf("\n");

        free(h_prices_cpu);
        free(h_prices_gpu);
        cudaFree(d_prices);
    }

    printf("====================================================\n");
    printf("  测试完成！\n");
    printf("====================================================\n");

    return 0;
}
