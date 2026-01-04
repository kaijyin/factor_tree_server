#!/bin/bash

# CUDA Toolkit 安装脚本
# 适用于 Ubuntu 22.04 LTS

set -e  # 遇到错误立即退出

echo "================================================"
echo "  CUDA Toolkit 12 安装脚本"
echo "  系统: Ubuntu 22.04 LTS"
echo "  GPU: NVIDIA GeForce RTX 2070"
echo "================================================"
echo ""

# 检查是否以 root 权限运行
if [ "$EUID" -ne 0 ]; then
    echo "请使用 sudo 运行此脚本"
    echo "命令: sudo bash install_cuda.sh"
    exit 1
fi

echo "[1/6] 添加 NVIDIA CUDA 仓库..."
if [ -f cuda-keyring_1.1-1_all.deb ]; then
    dpkg -i cuda-keyring_1.1-1_all.deb
else
    echo "错误: 找不到 cuda-keyring_1.1-1_all.deb"
    echo "请确保此文件在当前目录中"
    exit 1
fi

echo ""
echo "[2/6] 更新软件包列表..."
apt-get update

echo ""
echo "[3/6] 安装 CUDA Toolkit 12..."
apt-get install -y cuda-toolkit-12

echo ""
echo "[4/6] 创建符号链接（可选，便于访问）..."
if [ ! -e /usr/local/cuda ]; then
    ln -s /usr/local/cuda-12 /usr/local/cuda
    echo "已创建符号链接: /usr/local/cuda -> /usr/local/cuda-12"
else
    echo "/usr/local/cuda 已存在"
fi

echo ""
echo "[5/6] 设置环境变量..."
# 为当前用户设置环境变量
if ! grep -q "cuda-12/bin" ~/.bashrc 2>/dev/null; then
    echo "" >> ~/.bashrc
    echo "# CUDA Toolkit 12" >> ~/.bashrc
    echo 'export PATH=/usr/local/cuda-12/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
    echo "已添加环境变量到 ~/.bashrc"
else
    echo "环境变量已存在于 ~/.bashrc"
fi

# 为所有用户设置（可选）
cat > /etc/profile.d/cuda.sh << 'EOF'
export PATH=/usr/local/cuda-12/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH
EOF
chmod +x /etc/profile.d/cuda.sh
echo "已为所有用户设置环境变量"

echo ""
echo "[6/6] 验证安装..."
export PATH=/usr/local/cuda-12/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH

if command -v nvcc &> /dev/null; then
    echo ""
    echo "================================================"
    echo "  CUDA 安装成功！"
    echo "================================================"
    nvcc --version
    echo ""
    echo "================================================"
    echo "  下一步操作："
    echo "================================================"
    echo "1. 重新加载环境变量："
    echo "   source ~/.bashrc"
    echo ""
    echo "2. 或者重新登录系统"
    echo ""
    echo "3. 验证安装："
    echo "   nvcc --version"
    echo ""
    echo "4. 构建 CUDA 测试程序："
    echo "   cd /home/yin/code/quant/factor_tree_server/cuda_test"
    echo "   mkdir -p build && cd build"
    echo "   cmake .."
    echo "   make -j\$(nproc)"
    echo "================================================"
else
    echo ""
    echo "警告: nvcc 未找到，请检查安装是否成功"
    exit 1
fi
