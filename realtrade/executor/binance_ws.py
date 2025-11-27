"""Binance WebSocket订单执行器实现"""

import asyncio
import hmac
import hashlib
import json
import logging
import time
from typing import Dict, List
from datetime import datetime
import uuid

try:
    import websockets
except ImportError:
    websockets = None

try:
    import aiohttp
except ImportError:
    aiohttp = None

from .base import IOrderExecutor
from ..core.data_types import Order, OrderSide, OrderType, OrderStatus

logger = logging.getLogger(__name__)


class BinanceWSOrderExecutor(IOrderExecutor):
    """Binance永续合约WebSocket订单执行器"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网
        """
        self.testnet = testnet
        self.api_key = None
        self.api_secret = None

        # WebSocket URL
        # 根据币安文档：https://developers.binance.com/docs/zh-CN/derivatives/usds-margined-futures/websocket-api-general-info
        if testnet:
            self.ws_url = "wss://testnet.binancefuture.com/ws-fapi/v1"
        else:
            self.ws_url = "wss://ws-fapi.binance.com/ws-fapi/v1"

        # 连接状态
        self.ws = None
        self.connected = False
        self._listen_task = None

        # 数据缓存
        self.orders: Dict[str, Order] = {}  # order_id -> Order
        self.positions: Dict[str, float] = {}  # symbol -> position
        self.prices: Dict[str, float] = {}  # symbol -> price

        # 请求响应映射
        self.pending_requests: Dict[str, asyncio.Future] = {}  # request_id -> Future

        # 用户数据流
        self.listen_key = None
        self.user_data_ws = None
        self._user_data_task = None
        self._keep_alive_task = None  # listenKey保活任务
        self._reconnecting = False  # 重连标志

        # REST API配置（用于listenKey管理）
        if testnet:
            self.rest_base_url = "https://testnet.binancefuture.com"
        else:
            self.rest_base_url = "https://fapi.binance.com"

        # 代理配置
        self.http_proxy = None

    async def initialize(self, api_key: str, api_secret: str, **kwargs):
        """初始化WebSocket连接"""
        if websockets is None:
            raise RuntimeError("websockets库未安装，请运行: pip install websockets")

        if aiohttp is None:
            raise RuntimeError("aiohttp库未安装，请运行: pip install aiohttp")

        self.api_key = api_key
        self.api_secret = api_secret

        # 设置代理（如果提供）
        self.http_proxy = kwargs.get("http_proxy", None)

        # 建立WebSocket连接
        await self._connect()

        # 启动用户数据流
        await self._start_user_data_stream()

        # 加载现有未成交订单和持仓
        await self._load_existing_orders_and_positions()

        logger.info(f"Binance WebSocket交易执行器已初始化 ({self.get_executor_name()})")

    async def _connect(self):
        """建立WebSocket连接"""
        try:
            # websockets库会自动回复服务器的ping消息
            self.ws = await websockets.connect(self.ws_url)
            self.connected = True

            # 启动消息监听
            self._listen_task = asyncio.create_task(self._listen())

            logger.info("Binance WebSocket已连接（服务器将每3分钟发送ping）")
        except Exception as e:
            logger.error(f"连接Binance WebSocket失败: {e}")
            raise

    async def _listen(self):
        """
        监听WebSocket消息

        根据Binance文档：
        - 服务器每3分钟发送ping
        - 客户端必须回复pong（payload与ping一致）
        - 10分钟内未收到pong则断开连接
        - 单次连接有效期为24小时
        """
        while self.connected:
            try:
                # websockets库会自动处理ping/pong
                # 当收到ping时，会自动回复pong
                message = await asyncio.wait_for(
                    self.ws.recv(), timeout=600.0
                )  # 10分钟超时
                data = json.loads(message)
                await self._handle_message(data)
            except asyncio.TimeoutError:
                # 10分钟没有消息（包括ping），可能连接异常
                logger.warning("10分钟未收到任何消息（包括ping），连接可能异常")
                if self.connected and not self._reconnecting:
                    await self._reconnect()
                break
            except (
                websockets.ConnectionClosed,
                websockets.ConnectionClosedError,
                websockets.WebSocketException,
            ) as e:
                # WebSocket连接异常，需要重连
                logger.warning(f"WebSocket连接异常: {e}")
                if self.connected and not self._reconnecting:
                    await self._reconnect()
                break
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {e}, message: {message}")
            except Exception as e:
                # 数据处理错误，记录并继续（避免单次错误导致连接中断）
                logger.error(f"处理WebSocket消息失败: {e}")
                await asyncio.sleep(1)

    async def _handle_message(self, data: dict):
        """处理WebSocket消息"""
        # 处理请求响应
        if "id" in data:
            request_id = data["id"]
            if request_id in self.pending_requests:
                future = self.pending_requests.pop(request_id)
                if not future.done():
                    future.set_result(data)

        # 处理订单更新
        if data.get("e") == "ORDER_TRADE_UPDATE":
            await self._handle_order_update(data["o"])

    async def _handle_order_update(self, order_data: dict):
        """处理订单更新"""
        order_id = str(order_data["i"])

        if order_id in self.orders:
            order = self.orders[order_id]

            # 更新状态
            status_map = {
                "NEW": OrderStatus.NEW,
                "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
                "FILLED": OrderStatus.FILLED,
                "CANCELED": OrderStatus.CANCELED,
                "REJECTED": OrderStatus.REJECTED,
            }
            order.status = status_map.get(order_data["X"], OrderStatus.REJECTED)
            order.filled_qty = float(order_data.get("z", 0))
            order.avg_price = float(order_data.get("ap", 0))

            logger.debug(f"订单更新: {order.symbol} {order_id} -> {order.status.value}")

    async def _start_user_data_stream(self):
        """
        启动用户数据流

        注意：
        - listenKey有效期为60分钟
        - 需要每30分钟延期一次
        - websockets库会自动回复服务器的ping
        """
        try:
            # 获取listenKey（需要通过REST API）
            import aiohttp

            async with aiohttp.ClientSession() as session:
                headers = {"X-MBX-APIKEY": self.api_key}
                async with session.post(
                    f"{self.rest_base_url}/fapi/v1/listenKey",
                    headers=headers,
                    proxy=self.http_proxy,
                ) as response:
                    data = await response.json()
                    if "listenKey" in data:
                        self.listen_key = data["listenKey"]
                    else:
                        logger.error(f"获取listenKey失败: {data}")
                        raise Exception(f"获取listenKey失败: {data}")

            # 连接用户数据流WebSocket（不设置ping_interval，服务器会主动ping）
            user_ws_url = f"wss://fstream.binance.com/ws/{self.listen_key}"
            if self.testnet:
                user_ws_url = f"wss://stream.binancefuture.com/ws/{self.listen_key}"

            self.user_data_ws = await websockets.connect(user_ws_url)
            self._user_data_task = asyncio.create_task(self._listen_user_data())

            # 启动listenKey保活任务（每30分钟延期一次）
            self._keep_alive_task = asyncio.create_task(self._keep_alive_listen_key())

            logger.info(
                f"用户数据流已启动 (listenKey: {self.listen_key[:8]}..., "
                f"服务器每3分钟发送ping，客户端自动回复pong)"
            )
        except Exception as e:
            logger.error(f"启动用户数据流失败: {e}")
            raise

    async def _listen_user_data(self):
        """
        监听用户数据流

        用户数据流也遵循同样的ping/pong机制：
        - 服务器每3分钟发送ping
        - websockets库自动回复pong
        """
        while self.connected:
            try:
                # 10分钟超时（服务器应该每3分钟发送ping）
                message = await asyncio.wait_for(
                    self.user_data_ws.recv(), timeout=600.0
                )
                data = json.loads(message)

                # 处理账户更新
                if data.get("e") == "ACCOUNT_UPDATE":
                    await self._handle_account_update(data["a"])

                # 处理订单更新
                elif data.get("e") == "ORDER_TRADE_UPDATE":
                    await self._handle_order_update(data["o"])

            except asyncio.TimeoutError:
                # 10分钟没有消息，连接异常
                logger.warning("用户数据流10分钟未收到消息，连接可能异常")
                if self.connected and not self._reconnecting:
                    await self._reconnect_user_data_stream()
                break
            except (
                websockets.ConnectionClosed,
                websockets.ConnectionClosedError,
                websockets.WebSocketException,
            ) as e:
                # WebSocket连接异常，需要重连
                logger.warning(f"用户数据流WebSocket连接异常: {e}")
                if self.connected and not self._reconnecting:
                    await self._reconnect_user_data_stream()
                break
            except json.JSONDecodeError as e:
                logger.error(f"用户数据流JSON解析失败: {e}")
            except Exception as e:
                # 数据处理错误，记录并继续（避免单次错误导致连接中断）
                logger.error(f"处理用户数据流消息失败: {e}")
                await asyncio.sleep(1)

    async def _handle_account_update(self, account_data: dict):
        """处理账户更新"""
        # 更新持仓
        for pos in account_data.get("P", []):
            symbol = pos["s"]
            qty = float(pos["pa"])
            self.positions[symbol] = qty

    async def _rest_request(
        self, method: str, endpoint: str, params: dict = None, signed: bool = True
    ) -> dict:
        """
        发送REST API请求

        Args:
            method: HTTP方法 (GET, POST等)
            endpoint: API端点路径
            params: 请求参数
            signed: 是否需要签名

        Returns:
            响应数据
        """
        url = f"{self.rest_base_url}{endpoint}"
        headers = {"X-MBX-APIKEY": self.api_key}

        if params is None:
            params = {}

        # 添加签名
        if signed:
            timestamp = int(time.time() * 1000)
            params["timestamp"] = timestamp

            # 构造签名字符串
            query_string = "&".join([f"{k}={v}" for k, v in sorted(params.items())])
            signature = hmac.new(
                self.api_secret.encode(),
                query_string.encode(),
                hashlib.sha256,
            ).hexdigest()
            params["signature"] = signature

        # 发送请求
        async with aiohttp.ClientSession() as session:
            if method == "GET":
                async with session.get(
                    url, params=params, headers=headers, proxy=self.http_proxy
                ) as response:
                    return await response.json()
            elif method == "POST":
                async with session.post(
                    url, data=params, headers=headers, proxy=self.http_proxy
                ) as response:
                    return await response.json()
            elif method == "DELETE":
                async with session.delete(
                    url, params=params, headers=headers, proxy=self.http_proxy
                ) as response:
                    return await response.json()

    async def _load_existing_orders_and_positions(self):
        """加载现有未成交订单和持仓"""
        try:
            # 清空旧的订单缓存（重连时避免残留已成交的订单）
            self.orders.clear()

            # 获取持仓信息
            await self._fetch_positions()

            # 获取未成交订单
            await self._fetch_open_orders()

            logger.info(
                f"已加载 {len(self.positions)} 个持仓, "
                f"{len(self.orders)} 个未成交订单"
            )
        except Exception as e:
            logger.error(f"加载现有订单和持仓失败: {e}")

    async def _fetch_positions(self):
        """获取持仓信息"""
        try:
            # 获取持仓 - https://binance-docs.github.io/apidocs/futures/cn/#v2-user_data-2
            response = await self._rest_request(
                "GET", "/fapi/v2/positionRisk", {}, signed=True
            )

            if isinstance(response, list):
                for pos in response:
                    symbol = pos["symbol"]
                    # 安全转换持仓数量
                    qty_str = pos.get("positionAmt", "0")
                    try:
                        qty = float(qty_str) if qty_str else 0.0
                    except (ValueError, TypeError):
                        qty = 0.0

                    if abs(qty) > 1e-8:
                        self.positions[symbol] = qty
                        logger.info(f"加载持仓: {symbol} = {qty}")
            else:
                logger.error(f"获取持仓失败: {response}")
        except Exception as e:
            logger.error(f"获取持仓异常: {e}")

    async def _fetch_open_orders(self):
        """获取未成交订单"""
        try:
            # 获取当前挂单 - https://binance-docs.github.io/apidocs/futures/cn/#user_data-3
            response = await self._rest_request(
                "GET", "/fapi/v1/openOrders", {}, signed=True
            )

            if isinstance(response, list):
                for order_data in response:
                    symbol = order_data["symbol"]
                    order_id = str(order_data["orderId"])

                    # 构造Order对象
                    side = (
                        OrderSide.BUY if order_data["side"] == "BUY" else OrderSide.SELL
                    )

                    # 订单类型映射
                    ord_type = order_data["type"]
                    time_in_force = order_data.get("timeInForce", "")

                    if ord_type == "MARKET":
                        order_type = OrderType.MARKET
                    elif ord_type == "LIMIT":
                        if time_in_force == "GTX":
                            order_type = OrderType.MAKER_ONLY
                        else:
                            order_type = OrderType.LIMIT
                    else:
                        order_type = OrderType.LIMIT

                    # 状态映射
                    status_map = {
                        "NEW": OrderStatus.NEW,
                        "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
                        "FILLED": OrderStatus.FILLED,
                        "CANCELED": OrderStatus.CANCELED,
                        "REJECTED": OrderStatus.REJECTED,
                    }
                    status = status_map.get(order_data["status"], OrderStatus.NEW)

                    # 安全地转换数值字段
                    def safe_float(value, default=0.0):
                        """安全地将值转换为float，处理空字符串"""
                        if value == "" or value is None:
                            return default
                        try:
                            return float(value)
                        except (ValueError, TypeError):
                            return default

                    order = Order(
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        quantity=safe_float(order_data.get("origQty", 0)),
                        price=safe_float(order_data.get("price", 0)),
                    )
                    order.order_id = order_id
                    order.status = status
                    order.filled_qty = safe_float(order_data.get("executedQty", 0))
                    order.avg_price = safe_float(order_data.get("avgPrice", 0))
                    order.create_time = datetime.fromtimestamp(
                        int(order_data["time"]) / 1000
                    )

                    self.orders[order_id] = order
                    logger.info(f"加载未成交订单: {order}")
            else:
                logger.error(f"获取未成交订单失败: {response}")
        except Exception as e:
            logger.error(f"获取未成交订单异常: {e}")

    async def _send_request(self, method: str, params: dict) -> dict:
        """
        发送WebSocket请求

        Args:
            method: API方法名
            params: 请求参数

        Returns:
            响应数据
        """
        # 生成请求ID
        request_id = str(uuid.uuid4())

        # 添加API key和签名（SIGNED请求需要）
        timestamp = int(time.time() * 1000)
        params["apiKey"] = self.api_key
        params["timestamp"] = timestamp

        # 构造签名字符串
        query_string = "&".join([f"{k}={v}" for k, v in sorted(params.items())])
        signature = hmac.new(
            self.api_secret.encode(),
            query_string.encode(),
            hashlib.sha256,
        ).hexdigest()

        params["signature"] = signature

        # 构造请求
        request = {
            "id": request_id,
            "method": method,
            "params": params,
        }

        # 创建Future等待响应
        future = asyncio.Future()
        self.pending_requests[request_id] = future

        # 发送请求
        await self.ws.send(json.dumps(request))

        # 等待响应（超时30秒）
        try:
            response = await asyncio.wait_for(future, timeout=30.0)
            return response
        except asyncio.TimeoutError:
            self.pending_requests.pop(request_id, None)
            raise TimeoutError("WebSocket请求超时")

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            params = {
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": str(order.quantity),
            }

            # 处理订单类型
            if order.order_type == OrderType.MARKET:
                params["type"] = "MARKET"
            elif order.order_type == OrderType.LIMIT:
                params["type"] = "LIMIT"
                params["price"] = str(order.price)
                params["timeInForce"] = "GTC"
            elif order.order_type == OrderType.MAKER_ONLY:
                params["type"] = "LIMIT"
                params["price"] = str(order.price)
                params["timeInForce"] = "GTX"

            # 发送下单请求
            response = await self._send_request("order.place", params)

            if response.get("status") == 200:
                result = response["result"]
                order.order_id = str(result["orderId"])
                order.status = OrderStatus[result["status"]]
                order.create_time = datetime.fromtimestamp(result["updateTime"] / 1000)

                # 缓存订单
                self.orders[order.order_id] = order

                logger.info(
                    f"Binance WebSocket下单成功: {order.symbol} {order.side.value} "
                    f"{order.quantity} @ {order.price if order.price else 'MARKET'} "
                    f"(类型: {order.order_type.value})"
                )
            else:
                logger.error(f"Binance WebSocket下单失败: {response}")
                order.status = OrderStatus.REJECTED

            return order

        except Exception as e:
            logger.error(f"Binance WebSocket下单失败: {e}")
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            params = {
                "symbol": symbol,
                "orderId": int(order_id),
            }

            response = await self._send_request("order.cancel", params)

            success = response.get("status") == 200
            if success:
                logger.info(f"Binance WebSocket取消订单: {symbol} {order_id}")
                # 从缓存中移除
                self.orders.pop(order_id, None)

            return success
        except Exception as e:
            logger.error(f"Binance WebSocket取消订单失败: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        try:
            # 先从缓存获取
            if order_id in self.orders:
                return self.orders[order_id].status

            # 通过WebSocket查询
            params = {
                "symbol": symbol,
                "orderId": int(order_id),
            }

            response = await self._send_request("order.status", params)

            if response.get("status") == 200:
                result = response["result"]
                status_map = {
                    "NEW": OrderStatus.NEW,
                    "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
                    "FILLED": OrderStatus.FILLED,
                    "CANCELED": OrderStatus.CANCELED,
                }
                return status_map.get(result["status"], OrderStatus.REJECTED)

            return OrderStatus.REJECTED
        except Exception as e:
            logger.error(f"Binance WebSocket查询订单失败: {e}")
            return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        try:
            # 从缓存返回（通过用户数据流实时更新）
            if self.positions:
                return {k: v for k, v in self.positions.items() if abs(v) > 1e-8}

            # 如果缓存为空，通过WebSocket查询
            params = {}
            response = await self._send_request("account.position", params)

            result = {}
            if response.get("status") == 200:
                for pos in response["result"]:
                    qty = float(pos["positionAmt"])
                    if abs(qty) > 1e-8:
                        result[pos["symbol"]] = qty
                        self.positions[pos["symbol"]] = qty

            return result
        except Exception as e:
            logger.error(f"Binance WebSocket获取持仓失败: {e}")
            return {}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        # 从缓存获取（由market data source更新）
        return self.prices.get(symbol, 0.0)

    def update_price(self, symbol: str, price: float):
        """更新价格缓存（由market data source调用）"""
        self.prices[symbol] = price

    async def _keep_alive_listen_key(self):
        """保持listenKey有效（每30分钟延期一次）"""
        import aiohttp

        while self.connected:
            try:
                await asyncio.sleep(30 * 60)  # 30分钟

                if not self.listen_key:
                    continue

                # 延期listenKey
                async with aiohttp.ClientSession() as session:
                    headers = {"X-MBX-APIKEY": self.api_key}
                    async with session.put(
                        f"{self.rest_base_url}/fapi/v1/listenKey",
                        headers=headers,
                        json={"listenKey": self.listen_key},
                        proxy=self.http_proxy,
                    ) as response:
                        if response.status == 200:
                            logger.info("listenKey延期成功")
                        else:
                            logger.warning(f"listenKey延期失败: {response.status}")
                            # 尝试重新创建
                            await self._reconnect_user_data_stream()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"保活listenKey失败: {e}")
                await asyncio.sleep(60)

    async def _reconnect_user_data_stream(self):
        """重新连接用户数据流"""
        if self._reconnecting:
            return

        self._reconnecting = True
        logger.info("尝试重新连接用户数据流...")

        try:
            # 关闭旧连接
            if self.user_data_ws:
                await self.user_data_ws.close()

            if self._user_data_task:
                self._user_data_task.cancel()

            if self._keep_alive_task:
                self._keep_alive_task.cancel()

            # 等待一段时间
            await asyncio.sleep(5)

            # 重新启动
            await self._start_user_data_stream()

            # 重连后重新加载订单和持仓（断线期间可能有变化）
            await self._load_existing_orders_and_positions()

            logger.info("用户数据流重连成功")

        except Exception as e:
            logger.error(f"用户数据流重连失败: {e}")
            # 继续尝试
            await asyncio.sleep(10)
            if self.connected:
                asyncio.create_task(self._reconnect_user_data_stream())
        finally:
            self._reconnecting = False

    async def _reconnect(self):
        """重新连接主WebSocket"""
        if self._reconnecting:
            return

        self._reconnecting = True
        logger.info("尝试重新连接主WebSocket...")

        retry_count = 0
        max_retries = 5

        while retry_count < max_retries and self.connected:
            try:
                # 关闭旧连接
                if self.ws:
                    await self.ws.close()

                if self._listen_task:
                    self._listen_task.cancel()

                # 等待一段时间（指数退避）
                wait_time = min(5 * (2**retry_count), 60)
                logger.info(f"等待 {wait_time} 秒后重连...")
                await asyncio.sleep(wait_time)

                # 重新连接
                await self._connect()

                # 重连后重新加载订单和持仓（断线期间可能有变化）
                await self._load_existing_orders_and_positions()

                logger.info("主WebSocket重连成功")
                break

            except Exception as e:
                retry_count += 1
                logger.error(f"重连失败 (尝试 {retry_count}/{max_retries}): {e}")

                if retry_count >= max_retries:
                    logger.error("达到最大重连次数，停止重连")
                    self.connected = False
                    break

        self._reconnecting = False

    async def disconnect(self):
        """断开连接"""
        self.connected = False

        # 关闭WebSocket
        if self.ws:
            await self.ws.close()

        if self.user_data_ws:
            await self.user_data_ws.close()

        # 取消任务
        if self._listen_task:
            self._listen_task.cancel()

        if self._user_data_task:
            self._user_data_task.cancel()

        logger.info("Binance WebSocket已断开")

    def get_executor_name(self) -> str:
        return "Binance WebSocket" + (" Testnet" if self.testnet else "")
