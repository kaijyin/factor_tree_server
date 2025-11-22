# 实盘系统部署指南

本文档提供实盘系统的详细部署流程和最佳实践。

## 部署前检查清单

### 1. 环境准备

- [ ] Python 3.8+
- [ ] 足够的内存（建议≥2GB）
- [ ] 稳定的网络连接
- [ ] 服务器或VPS（建议使用低延迟节点）

### 2. 依赖安装

```bash
pip install lightgbm torch polars websockets binance-connector python-okx factor-tree pytz
```

### 3. 数据准备

- [ ] 已训练的模型文件
  - `model.txt` (LGBM) 或 `model.pth` (MLP)
  - `factor_idx_dict.json`
  - `symbol_idx_dict.json`
- [ ] 分桶阈值文件 (`bucket_thresholds.json`)
- [ ] Symbol列表文件

### 4. API密钥

- [ ] 已创建交易所API密钥
- [ ] 已确认权限（读取、交易）
- [ ] 已限制IP（可选）
- [ ] 已测试API连接

## 部署步骤

### 步骤1: 克隆代码

```bash
cd /home/yin/code/agent/factor_tree_server
```

### 步骤2: 预计算分桶阈值

```bash
python scripts/precompute_bucket_thresholds.py \
  --symbols BTCUSDT ETHUSDT BNBUSDT \
  --month 202411 \
  --data-dir data/trades \
  --output config/bucket_thresholds.json
```

### 步骤3: 创建配置文件

```bash
cp config/realtrade_example.json config/realtrade.json
```

编辑 `config/realtrade.json`，填写：
- 交易对列表
- 因子表达式
- 模型路径
- API密钥

### 步骤4: 测试组件

```bash
python scripts/test_realtrade_components.py
```

### 步骤5: 启动系统（测试模式）

首次启动建议使用测试网：

```json
{
  "testnet": true,
  ...
}
```

```bash
cd realtrade
python main.py --config ../config/realtrade.json --log-level DEBUG
```

### 步骤6: 监控运行

在另一个终端查看日志：

```bash
tail -f logs/realtrade.log
```

### 步骤7: 切换到生产环境

确认测试无误后，修改配置：

```json
{
  "testnet": false,
  ...
}
```

## 生产环境配置

### 使用systemd守护进程

创建服务文件 `/etc/systemd/system/realtrade.service`:

```ini
[Unit]
Description=Realtime Trading System
After=network.target

[Service]
Type=simple
User=yin
WorkingDirectory=/home/yin/code/agent/factor_tree_server/realtrade
ExecStart=/usr/bin/python3 main.py --config ../config/realtrade.json
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

启动服务：

```bash
sudo systemctl daemon-reload
sudo systemctl enable realtrade
sudo systemctl start realtrade
```

查看状态：

```bash
sudo systemctl status realtrade
```

### 使用screen或tmux

```bash
screen -S realtrade
cd /home/yin/code/agent/factor_tree_server/realtrade
python main.py --config ../config/realtrade.json
# 按 Ctrl+A+D 分离会话
```

重新连接：

```bash
screen -r realtrade
```

### 日志轮转

创建 `/etc/logrotate.d/realtrade`:

```
/home/yin/code/agent/factor_tree_server/logs/realtrade.log {
    daily
    rotate 30
    compress
    delaycompress
    notifempty
    create 0644 yin yin
}
```

## 监控与告警

### 1. 系统监控

监控关键指标：
- CPU使用率
- 内存使用率
- 磁盘空间
- 网络连接状态

### 2. 应用监控

监控内容：
- WebSocket连接状态
- 订单执行成功率
- 数据接收频率
- 因子计算时间

### 3. 告警配置

建议设置告警：
- 系统停止运行
- WebSocket断连超过5分钟
- 订单拒绝率>10%
- 内存使用率>80%

### 示例：使用Python发送告警

```python
import smtplib
from email.mime.text import MIMEText

def send_alert(subject, message):
    msg = MIMEText(message)
    msg['Subject'] = f'[实盘告警] {subject}'
    msg['From'] = 'alert@example.com'
    msg['To'] = 'admin@example.com'

    with smtplib.SMTP('smtp.example.com') as server:
        server.send_message(msg)
```

## 备份策略

### 1. 状态文件备份

定期备份 `cache/factor_tree_states/`:

```bash
# 创建备份脚本 backup_states.sh
#!/bin/bash
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf backups/states_$DATE.tar.gz cache/factor_tree_states/
# 保留最近30天的备份
find backups/ -name "states_*.tar.gz" -mtime +30 -delete
```

添加到crontab（每6小时备份一次）：

```bash
0 */6 * * * /home/yin/code/agent/factor_tree_server/backup_states.sh
```

### 2. 配置文件备份

```bash
cp config/realtrade.json config/realtrade.json.bak
```

### 3. 日志备份

日志已通过logrotate自动轮转和压缩。

## 故障恢复

### 场景1: 系统崩溃

1. 检查日志：`tail -n 100 logs/realtrade.log`
2. 检查状态文件是否完整
3. 如果状态文件损坏，从备份恢复
4. 重启系统

### 场景2: 网络断线

系统会自动重连，但如果长时间断线：

1. 手动重启系统
2. 系统会进入warmup阶段
3. 等待warmup完成后恢复交易

### 场景3: API限流

1. 检查API调用频率
2. 如果被限流，等待限制解除
3. 考虑降低调用频率或升级API级别

## 性能优化

### 1. 系统优化

```bash
# 增加文件描述符限制
ulimit -n 65535

# 优化网络参数
sudo sysctl -w net.core.rmem_max=16777216
sudo sysctl -w net.core.wmem_max=16777216
```

### 2. Python优化

```python
# 使用更快的JSON库
import ujson as json  # 替代标准json

# 启用JIT编译（如果使用NumPy）
import os
os.environ['NUMEXPR_MAX_THREADS'] = '4'
```

### 3. 数据库优化

如果使用数据库存储历史数据：

```sql
-- 创建索引
CREATE INDEX idx_timestamp ON trades(timestamp);
CREATE INDEX idx_symbol ON trades(symbol);
```

## 安全最佳实践

### 1. API密钥安全

```bash
# 使用环境变量
export BINANCE_API_KEY="your_key"
export BINANCE_API_SECRET="your_secret"

# 配置文件中引用
{
  "api_key": "${BINANCE_API_KEY}",
  "api_secret": "${BINANCE_API_SECRET}"
}
```

### 2. 服务器安全

```bash
# 配置防火墙
sudo ufw enable
sudo ufw allow 22/tcp  # SSH
sudo ufw allow from 203.0.113.0/24  # 仅允许特定IP

# 禁用root登录
sudo sed -i 's/PermitRootLogin yes/PermitRootLogin no/' /etc/ssh/sshd_config
sudo systemctl restart sshd
```

### 3. 权限控制

```bash
# 限制文件权限
chmod 600 config/realtrade.json
chmod 700 cache/factor_tree_states/
```

## 升级指南

### 代码升级

```bash
# 备份当前版本
cp -r realtrade realtrade.bak

# 更新代码
git pull origin main

# 测试新版本
python scripts/test_realtrade_components.py

# 如果测试通过，重启系统
sudo systemctl restart realtrade
```

### 模型升级

```bash
# 备份旧模型
cp -r output/model/lgbm_cs/baseline_30m output/model/lgbm_cs/baseline_30m.bak

# 部署新模型
cp -r /path/to/new/model output/model/lgbm_cs/baseline_30m

# 重启系统（系统会自动加载新模型）
sudo systemctl restart realtrade
```

## 常见问题

**Q: 如何快速停止系统？**

A: `sudo systemctl stop realtrade` 或在screen/tmux中按Ctrl+C

**Q: 如何查看当前持仓？**

A: 系统不持久化持仓，可以通过交易所API查询实际持仓

**Q: 更新配置后需要重启吗？**

A: 是的，配置变更需要重启系统才能生效

**Q: 如何处理warmup时间过长？**

A: 可以手动加载历史状态文件来跳过warmup

## 联系支持

遇到问题请查看：
- 日志文件: `logs/realtrade.log`
- 错误堆栈
- 系统资源使用情况

提issue时请提供：
1. 错误日志（最后100行）
2. 配置文件（隐藏敏感信息）
3. 系统环境信息
4. 问题复现步骤

