# WebSocket断连重连机制完善文档

## 概述

根据Binance和OKX官方文档，我们完善了所有WebSocket连接的断连重连机制，确保系统在网络不稳定时能够自动恢复。

## 改进内容

### 1. Binance WebSocket Executor

#### listenKey保活机制
- **问题**：Binance的listenKey有效期为60分钟，过期后需要重新创建
- **解决**：启动后台任务，每30分钟自动延期一次listenKey
- **实现**：
  ```python
  async def _keep_alive_listen_key(self):
      while self.connected:
          await asyncio.sleep(30 * 60)  # 每30分钟延期
          # 发送PUT请求延期listenKey
  ```

#### Ping/Pong保活机制（重要）
- **Binance机制**：服务器每3分钟主动发送ping，客户端必须回复pong
- **关键点**：
  - **服务器主动ping**：不需要客户端设置ping_interval
  - **自动回复pong**：websockets库会自动回复服务器的ping
  - **payload一致**：pong的payload必须与ping一致
  - **10分钟超时**：如果服务器10分钟内没有收到pong，连接将断开
  - **24小时有效期**：单次连接有效期仅为24小时
- **实现**：
  - 不设置ping_interval参数
  - websockets库自动处理服务器发送的ping
  - 10分钟超时检测（服务器应该每3分钟发送ping）
- **参考**：[Binance WebSocket API基本信息](https://developers.binance.com/docs/zh-CN/derivatives/usds-margined-futures/websocket-api-general-info)

#### 指数退避重连
- **问题**：网络抖动时频繁重连会加重服务器压力
- **解决**：实现指数退避策略
  - 第1次重试：等待5秒
  - 第2次重试：等待10秒
  - 第3次重试：等待20秒
  - 最大等待时间：60秒
  - 最大重试次数：5次

#### 用户数据流独立重连
- **问题**：用户数据流断开不应影响主连接
- **解决**：独立的重连函数`_reconnect_user_data_stream()`
  - 自动重新获取listenKey
  - 重新建立用户数据流连接
  - 不影响主WebSocket连接

### 2. OKX WebSocket Executor

#### Ping保活机制
- **问题**：OKX要求30秒内必须有消息交互
- **解决**：每25秒发送一次ping字符串
  ```python
  await self.ws.send("ping")  # OKX使用字符串"ping"
  ```

#### 登录过期处理
- **问题**：登录会话可能过期
- **解决**：检测登录过期错误消息，自动重新登录
  ```python
  if "login" in error_msg.lower() or "auth" in error_msg.lower():
      await self._reconnect()
  ```

#### 指数退避重连
- 与Binance相同的策略
- 最大重试次数：5次
- 重连标志防止并发重连

### 3. Market Data Source改进

#### Binance Market Data
**Trade流和BookTicker流独立重连**：
- 每个symbol的trade订阅独立重连
- 每个symbol的bookTicker订阅独立重连
- 使用websockets的ping_interval=20自动保活
- 60秒超时检测

**指数退避重连**：
- 最大重试次数：10次（市场数据允许更多重试）
- 重连日志包含重试次数和等待时间

#### OKX Market Data
**Channel级别重连**：
- 独立重连trade频道
- 独立重连bbo-tbt（BookTicker）频道
- 错误消息检测和日志记录

**自动重新订阅**：
- 重连后自动发送订阅消息
- 处理订阅错误响应

## 重连策略对比

| 组件 | Ping机制 | 超时检测 | 重试次数 | 退避策略 |
|------|---------|---------|---------|---------|
| Binance Executor | 服务器3分钟主动ping | 10分钟 | 5次 | 指数退避 |
| OKX Executor | 客户端25秒主动ping | 60秒 | 5次 | 指数退避 |
| Binance Market | 服务器3分钟主动ping | 10分钟 | 10次 | 指数退避 |
| OKX Market | 客户端20秒主动ping | 60秒 | 10次 | 指数退避 |

## 断连场景处理

### 场景1：网络短暂抖动
**现象**：WebSocket突然断开
**处理**：
1. 检测到ConnectionClosed异常
2. 等待5秒后重连
3. 重连成功，继续正常运行
4. 重置重试计数器

### 场景2：长时间网络中断
**现象**：多次重连失败
**处理**：
1. 第1次：等待5秒
2. 第2次：等待10秒
3. 第3次：等待20秒
4. 第4次：等待40秒
5. 第5次：等待60秒
6. 达到最大重试次数，停止重连，记录错误日志

### 场景3：listenKey过期
**现象**：用户数据流停止推送
**处理**：
1. 保活任务每30分钟延期listenKey
2. 如果延期失败，触发用户数据流重连
3. 重新获取新的listenKey
4. 重新建立用户数据流连接

### 场景4：OKX登录过期
**现象**：收到authentication错误
**处理**：
1. 检测到登录相关错误消息
2. 触发完整重连流程
3. 重新登录认证
4. 重新订阅所有频道

### 场景5：无消息超时
**现象**：长时间未收到任何消息（包括服务器的ping）
**处理**：
1. **Binance**：10分钟未收到消息（服务器应该每3分钟发送ping），触发重连
2. **OKX**：60秒未收到消息，客户端发送ping检测，失败则重连
3. **websockets库**：自动处理ping/pong消息

### 场景6：24小时连接过期（Binance特有）
**现象**：连接达到24小时有效期
**处理**：
1. 连接会被服务器主动断开
2. 触发自动重连流程
3. 重新建立新的连接
4. 重新订阅所有频道

## 监控指标

建议监控以下指标以评估WebSocket健康状态：

1. **重连次数**：每小时的重连次数
2. **重连成功率**：重连成功次数/总重连次数
3. **连接持续时间**：两次重连之间的时间
4. **消息延迟**：收到消息的时间戳与实际时间的差异
5. **listenKey延期成功率**：Binance特有指标

## 日志示例

### 正常运行
```
INFO - Binance WebSocket已连接
INFO - 用户数据流已启动 (listenKey: abc12345...)
INFO - listenKey延期成功
DEBUG - 发送WebSocket ping
DEBUG - 收到pong响应
```

### 断连重连
```
WARNING - WebSocket连接已关闭
INFO - 尝试重新连接主WebSocket...
INFO - 等待 5 秒后重连...
INFO - 主WebSocket重连成功
INFO - 用户数据流已启动 (listenKey: def67890...)
```

### 多次重连失败
```
WARNING - WebSocket连接已关闭
ERROR - 重连失败 (尝试 1/5): Connection timeout
INFO - 等待 5 秒后重连...
ERROR - 重连失败 (尝试 2/5): Connection timeout
INFO - 等待 10 秒后重连...
ERROR - 重连失败 (尝试 3/5): Connection timeout
INFO - 等待 20 秒后重连...
ERROR - 达到最大重连次数，停止重连
```

## 最佳实践

### 1. 生产环境配置
```json
{
    "use_websocket": true,
    "stabilization_minutes": 2
}
```
- 启动后等待2分钟，确保所有WebSocket连接稳定

### 2. 网络监控
- 部署网络监控工具
- 设置WebSocket断连告警
- 监控重连频率

### 3. 日志分析
- 定期分析重连日志
- 识别频繁断连的symbol
- 优化网络配置

### 4. 容灾准备
- 准备备用网络路径
- 配置代理服务器
- 实施多区域部署

## 故障排查

### 问题1：频繁断连
**检查**：
```bash
grep "WebSocket断开" logs/*.log | wc -l
```

**可能原因**：
- 网络不稳定
- 防火墙限制
- 服务器端限制

**解决**：
- 检查网络质量
- 配置代理
- 联系交易所技术支持

### 问题2：listenKey延期失败
**检查**：
```bash
grep "listenKey延期失败" logs/*.log
```

**可能原因**：
- API密钥权限不足
- REST API调用失败

**解决**：
- 检查API密钥权限
- 验证REST API连接
- 查看API限流状态

### 问题3：订单状态未及时更新
**检查**：
```bash
grep "订单更新" logs/*.log | tail -20
```

**可能原因**：
- 用户数据流断开
- listenKey过期
- WebSocket消息延迟

**解决**：
- 检查用户数据流连接状态
- 验证listenKey有效性
- 查看WebSocket延迟

## 参考文档

- [Binance用户数据流文档](https://developers.binance.com/docs/zh-CN/derivatives/usds-margined-futures/user-data-streams)
- [Binance WebSocket市场流](https://developers.binance.com/docs/zh-CN/derivatives/usds-margined-futures/websocket-market-streams)
- [Binance WebSocket API通用信息](https://developers.binance.com/docs/zh-CN/derivatives/usds-margined-futures/websocket-api-general-info)
- [OKX WebSocket概览](https://www.okx.com/docs-v5/zh/#overview-websocket-overview)

## 更新日志

**版本**: 2025-11-24

**改进项**：
- ✅ Binance listenKey保活机制
- ✅ 指数退避重连策略
- ✅ 独立的用户数据流重连
- ✅ OKX ping保活机制
- ✅ 登录过期自动重连
- ✅ Market Data独立重连
- ✅ 完整的错误处理和日志记录

---

**提示**：建议在测试网环境充分测试断连重连功能，模拟各种网络故障场景。

