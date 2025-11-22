# 快速启动指南

5分钟快速上手实盘交易系统。

## 步骤1: 安装依赖（1分钟）

```bash
pip install lightgbm torch polars websockets binance-connector python-okx pytz
```

## 步骤2: 准备数据（2分钟）

### 2.1 预计算分桶阈值

```bash
# 方式1: 从历史数据计算（推荐）
python scripts/precompute_bucket_thresholds.py \
  --symbols BTCUSDT ETHUSDT BNBUSDT \
  --month 202411 \
  --output config/bucket_thresholds.json

# 方式2: 手动创建（快速测试）
cat > config/bucket_thresholds.json << EOF
{
  "BTCUSDT": [100, 500, 5000, 50000],
  "ETHUSDT": [50, 300, 3000, 30000],
  "BNBUSDT": [30, 200, 2000, 20000]
}
EOF
```

### 2.2 确认模型文件

确保以下文件存在：
```
output/model/lgbm_cs/baseline_30m/
├── model.txt
├── factor_idx_dict.json
└── symbol_idx_dict.json
```

## 步骤3: 配置API（1分钟）

```bash
# 复制配置模板
cp config/realtrade_example.json config/realtrade.json

# 编辑配置文件
nano config/realtrade.json  # 或使用你喜欢的编辑器
```

**必须修改的字段**:
- `api_key`: 你的Binance API Key
- `api_secret`: 你的Binance API Secret
- `symbols`: 你想交易的币种列表
- `testnet`: 首次运行建议设为 `true`

**可选修改**:
- `factor_expressions`: 因子列表
- `long_segments`: 做多的分组
- `short_segments`: 做空的分组

## 步骤4: 启动系统（1分钟）

```bash
cd realtrade
python main.py --config ../config/realtrade.json
```

## 首次运行检查清单

启动后，查看日志确认：

- ✅ 行情数据源已连接
- ✅ 开始接收trades数据
- ✅ 数据缓冲区正常
- ✅ 进入Warmup阶段
- ✅ 周期处理正常

## 常见问题快速解决

### Q1: 提示"模型文件不存在"

```bash
# 检查模型路径
ls -lh output/model/lgbm_cs/baseline_30m/

# 修改配置文件中的 model_path
```

### Q2: 提示"分桶阈值文件不存在"

```bash
# 快速创建默认阈值
mkdir -p config
echo '{"BTCUSDT": [100, 500, 5000, 50000]}' > config/bucket_thresholds.json
```

### Q3: WebSocket连接失败

```bash
# 检查网络
ping api.binance.com

# 使用代理（如果需要）
export https_proxy=http://127.0.0.1:7890
```

### Q4: API密钥错误

```bash
# 验证API密钥
curl -X GET 'https://fapi.binance.com/fapi/v2/balance' \
  -H 'X-MBX-APIKEY: YOUR_API_KEY'
```

## 测试模式 vs 生产模式

### 测试模式（推荐首次运行）

```json
{
  "testnet": true,
  "symbols": ["BTCUSDT"],  // 只用一个symbol测试
  ...
}
```

### 生产模式

```json
{
  "testnet": false,
  "symbols": ["BTCUSDT", "ETHUSDT", ...],
  ...
}
```

## 监控运行

### 查看实时日志

```bash
tail -f logs/realtrade.log
```

### 关键日志标识

- `📊` 数据采集
- `⚙️` 字段聚合
- `🧮` 因子计算
- `🤖` 信号生成
- `⏳` Warmup进度
- `💰` 订单执行
- `✅` 周期完成
- `❌` 错误

## 停止系统

```bash
# 方法1: 键盘中断
Ctrl + C

# 方法2: 如果使用systemd
sudo systemctl stop realtrade
```

## 下一步

- 📖 阅读完整文档: [README.md](README.md)
- 🚀 部署到生产: [DEPLOYMENT.md](DEPLOYMENT.md)
- 🔧 自定义配置: 查看 `config/` 目录下的示例
- 🧪 运行测试: `python scripts/test_realtrade_components.py`

## 示例配置

### 最简配置（Binance + LGBM）

```json
{
  "symbols": ["BTCUSDT"],
  "factor_expressions": ["ts_mean(@close, 30)"],
  "market_data_source": "binance",
  "order_executor": "binance",
  "testnet": true,
  "model_type": "lgbm",
  "model_path": "output/model/lgbm_cs/baseline_30m",
  "bucket_threshold_file": "config/bucket_thresholds.json",
  "api_key": "YOUR_KEY",
  "api_secret": "YOUR_SECRET"
}
```

### 高级配置（OKX + MLP）

```json
{
  "symbols": ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
  "factor_expressions": [
    "ts_mean(@close, 30)",
    "ts_std(@close, 30)",
    "imbalance(@buy_amt,@sell_amt)"
  ],
  "market_data_source": "binance",
  "order_executor": "okx",
  "testnet": false,
  "model_type": "mlp",
  "model_path": "output/model/mlp_cs/deep_mlp",
  "model_config": {
    "hidden_dim": 64,
    "n_layers": 4,
    "dropout": 0.1
  },
  "bucket_threshold_file": "config/bucket_thresholds.json",
  "seg_num": 20,
  "long_segments": [19],
  "short_segments": [0],
  "api_key": "YOUR_OKX_KEY",
  "api_secret": "YOUR_OKX_SECRET",
  "passphrase": "YOUR_OKX_PASSPHRASE"
}
```

## 安全提示 ⚠️

1. **首次运行务必使用测试网** (`testnet: true`)
2. **小资金测试**: 生产环境先用小金额测试
3. **设置止损**: 在交易所层面设置最大亏损
4. **备份密钥**: 妥善保管API密钥
5. **监控运行**: 定期检查系统状态

## 获取帮助

- 📚 查看完整文档
- 🐛 报告问题: GitHub Issues
- 💬 社区讨论: Discord/Telegram

---

Happy Trading! 🚀

