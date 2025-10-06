# Polymarket 延迟测试 - Rust 版本

## 功能说明

Rust 版本的延迟测试脚本，用于测试从发送订单到 WebSocket 收到该交易的时间间隔。

## 文件说明

- `test_delay_simple.rs` - 简化版本，专注于核心功能
- `test_delay.rs` - 完整版本，包含 EIP-712 签名实现
- `Cargo.toml` - 项目依赖配置

## 编译和运行

### 1. 安装 Rust

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```

### 2. 设置环境变量

```bash
export POLY_PRIVATE_KEY="your_private_key_here"
export PROXY_ADDRESS="your_proxy_address_here"
export TOKEN_ID="87764548274249185790544535749068827438576075246785627980243725233537059852677"
```

### 3. 编译项目

```bash
cargo build --release
```

### 4. 运行测试

#### 简化版本（推荐）
```bash
cargo run --bin test_delay
```

#### 完整版本
```bash
cargo run --bin test_delay_full
```

## 工作原理

1. **连接 WebSocket**: 连接到 Polymarket 的 WebSocket 服务
2. **订阅市场数据**: 订阅指定 token 的市场事件
3. **发送测试订单**: 发送一笔 1 美元的市价买单
4. **监听交易事件**: 等待 WebSocket 收到匹配的交易事件
5. **计算延迟**: 记录从发送订单到收到交易事件的时间间隔

## 匹配条件

脚本会寻找满足以下条件的交易事件：
- 交易方向为 "BUY"（买单）
- 价格 × 数量 ≈ 1.0（允许 0.01 的误差）

## 输出信息

脚本会输出以下信息：
- 订单发送时间
- 交易接收时间
- 总延迟时间（秒）
- 交易详情（价格、数量、金额）

## 注意事项

### 简化版本限制

简化版本使用虚拟签名，**不能实际发送订单**。它主要用于：
- 测试 WebSocket 连接和消息处理
- 验证延迟测试逻辑
- 作为完整实现的参考

### 完整版本

完整版本包含 EIP-712 签名实现，可以实际发送订单，但需要：
- 正确的 Polymarket 合约地址
- 完整的签名验证逻辑
- 实际的 API 凭证创建

## 开发说明

### 实现 EIP-712 签名

要实际发送订单，需要实现正确的 EIP-712 签名：

1. 获取 Polymarket 的域分隔符
2. 实现订单结构体的哈希
3. 创建最终的消息哈希
4. 使用私钥签名

### API 凭证

Polymarket 需要特定的 API 凭证格式，需要根据官方文档实现。

## 依赖说明

- `tokio` - 异步运行时
- `tokio-tungstenite` - WebSocket 客户端
- `reqwest` - HTTP 客户端
- `serde` - 序列化/反序列化
- `secp256k1` - 椭圆曲线加密
- `ethereum-types` - 以太坊类型定义
- `keccak` - Keccak 哈希函数

## 故障排除

1. **编译错误**: 确保 Rust 版本 >= 1.70
2. **网络连接**: 检查防火墙和代理设置
3. **API 错误**: 验证私钥和代理地址格式
4. **WebSocket 连接**: 检查 Polymarket WebSocket 服务状态
