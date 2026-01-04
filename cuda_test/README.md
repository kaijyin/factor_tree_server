# CUDA 性能测试项目

## 环境要求

- NVIDIA GPU（当前系统：RTX 2070）
- CUDA Toolkit 11.0 或更高版本
- CMake 3.18 或更高版本
- 支持 CUDA 的编译器

## 安装 CUDA Toolkit

### Ubuntu/Debian 系统

```bash
# 1. 添加 NVIDIA 仓库
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# 2. 安装 CUDA Toolkit
sudo apt-get install cuda-toolkit-12

# 3. 设置环境变量
echo 'export PATH=/usr/local/cuda-12/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# 4. 验证安装
nvcc --version
```

## 构建项目

```bash
# 进入项目目录
cd /home/yin/code/quant/factor_tree_server/cuda_test

# 创建构建目录
mkdir -p build
cd build

# 配置 CMake
cmake ..

# 编译
make

# 或者使用多线程编译加速
make -j$(nproc)
```

## 运行性能测试

### 1. 矩阵乘法性能测试
```bash
./matrix_mul
```

测试内容：
- CPU vs GPU 性能对比
- 不同矩阵大小（512x512 到 4096x4096）
- 加速比计算
- GFLOPS 性能指标

### 2. 蒙特卡洛模拟测试
```bash
./monte_carlo
```

测试内容：
- 蒙特卡洛期权定价
- 大规模随机数生成
- 并行计算性能

### 3. 滚动统计计算测试
```bash
./rolling_stats
```

测试内容：
- 时间序列统计计算
- 均值、方差、标准差
- 金融数据处理性能

## CMake 特性

- 自动检测 CUDA 安装位置
- Release 模式优化（-O3）
- 快速数学库（-use_fast_math）
- 行信息生成（便于性能分析）

## 性能优化建议

1. **使用 NVIDIA Nsight** 进行性能分析
   ```bash
   nsys profile --stats=true ./matrix_mul
   ```

2. **使用 NVIDIA Visual Profiler** 查看详细性能数据
   ```bash
   nvprof ./matrix_mul
   ```

3. **调整测试参数** 修改源码中的矩阵大小或迭代次数

## 故障排除

### 问题：找不到 nvcc
```bash
# 检查 CUDA 是否安装
which nvcc

# 如果没有，请按照上述步骤安装 CUDA Toolkit
```

### 问题：编译错误
```bash
# 清理构建目录
cd build
make clean
rm -rf *
cmake ..
make
```

### 问题：GPU 内存不足
修改测试代码中的矩阵大小，减少内存使用

## 预期性能

在 RTX 2070 上，矩阵乘法测试预期：
- 2048x2048 矩阵：约 10-30 倍加速
- 4096x4096 矩阵：约 50-100 倍加速
- GPU 性能：>100 GFLOPS

实际性能取决于：
- 矩阵大小
- GPU 时钟频率
- 内存带宽
- 优化级别
