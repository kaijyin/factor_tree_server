"""OKX WebSocket订单执行器实现"""

import asyncio
import base64
import copy
import hmac
import hashlib
import json
import logging
import time
from typing import Dict, List
from datetime import datetime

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


class OKXWSOrderExecutor(IOrderExecutor):
    """OKX永续合约WebSocket订单执行器"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网/模拟盘
        """
        self.testnet = testnet
        self.api_key = None
        self.api_secret = None
        self.passphrase = None

        # WebSocket URL
        if testnet:
            self.ws_url = "wss://wspap.okx.com:8443/ws/v5/private?brokerId=9999"
            self.public_ws_url = "wss://wspap.okx.com:8443/ws/v5/public?brokerId=9999"
            self.rest_base_url = "https://www.okx.com"  # 测试网也使用主网REST API
        else:
            self.ws_url = "wss://ws.okx.com:8443/ws/v5/private"
            self.public_ws_url = "wss://ws.okx.com:8443/ws/v5/public"
            self.rest_base_url = "https://www.okx.com"

        # 连接状态
        self.ws = None
        self.public_ws = None
        self.connected = False
        self._listen_task = None
        self._public_listen_task = None
        self._ping_task = None  # ping保活任务
        self._reconnecting = False  # 重连标志
        self._last_message_time = time.time()  # 最后一次消息时间

        # 数据缓存
        self.orders: Dict[str, Order] = {}  # order_id -> Order
        self.positions: Dict[str, float] = {}  # symbol -> position
        self.prices: Dict[str, float] = {}  # symbol -> price

        # 请求响应映射
        self.pending_requests: Dict[str, asyncio.Future] = {}  # request_id -> Future
        self._request_id_counter = 0  # 请求ID计数器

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
        self.passphrase = kwargs.get("passphrase")

        # 设置代理（如果提供）
        self.http_proxy = kwargs.get("http_proxy", None)

        if not self.passphrase:
            raise ValueError("OKX需要passphrase参数")

        # 建立WebSocket连接
        await self._connect()

        # 加载现有未成交订单和持仓
        await self._load_existing_orders_and_positions()

        logger.info(f"OKX WebSocket交易执行器已初始化 ({self.get_executor_name()})")

    def _generate_signature(
        self, timestamp: str, method: str, request_path: str, body: str = ""
    ) -> str:
        """生成签名"""
        message = timestamp + method + request_path + body
        mac = hmac.new(
            self.api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        )
        return base64.b64encode(mac.digest()).decode("utf-8")

    async def _rest_request(
        self, method: str, endpoint: str, params: dict = None
    ) -> dict:
        """
        发送REST API请求

        Args:
            method: HTTP方法 (GET, POST等)
            endpoint: API端点路径
            params: 请求参数

        Returns:
            响应数据
        """
        timestamp = datetime.utcnow().isoformat(timespec="milliseconds") + "Z"

        # 构造请求路径
        request_path = endpoint
        if method == "GET" and params:
            query_string = "&".join([f"{k}={v}" for k, v in params.items()])
            request_path = f"{endpoint}?{query_string}"

        # 生成签名
        body = ""
        if method == "POST" and params:
            body = json.dumps(params)

        sign = self._generate_signature(timestamp, method, request_path, body)

        # 构造请求头
        headers = {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
        }

        # 发送请求
        url = f"{self.rest_base_url}{request_path}"

        async with aiohttp.ClientSession() as session:
            if method == "GET":
                async with session.get(
                    url, headers=headers, proxy=self.http_proxy
                ) as response:
                    return await response.json()
            elif method == "POST":
                async with session.post(
                    url, headers=headers, data=body, proxy=self.http_proxy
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
            # 获取持仓 - https://www.okx.com/docs-v5/zh/#trading-account-rest-api-get-positions
            response = await self._rest_request(
                "GET", "/api/v5/account/positions", {"instType": "SWAP"}
            )

            if response.get("code") == "0":
                positions_data = response.get("data", [])
                for pos in positions_data:
                    inst_id = pos["instId"]
                    symbol = self._convert_symbol_back(inst_id)
                    qty = float(pos["pos"])  # 持仓张数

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
            # 获取活跃订单 - https://www.okx.com/docs-v5/zh/#order-book-trading-trade-get-order-list
            response = await self._rest_request(
                "GET", "/api/v5/trade/orders-pending", {"instType": "SWAP"}
            )

            if response.get("code") == "0":
                orders_data = response.get("data", [])
                for order_data in orders_data:
                    inst_id = order_data["instId"]
                    symbol = self._convert_symbol_back(inst_id)
                    order_id = order_data["ordId"]

                    # 构造Order对象
                    side = (
                        OrderSide.BUY if order_data["side"] == "buy" else OrderSide.SELL
                    )

                    # 订单类型映射
                    ord_type_map = {
                        "market": OrderType.MARKET,
                        "limit": OrderType.LIMIT,
                        "post_only": OrderType.MAKER_ONLY,
                    }
                    order_type = ord_type_map.get(
                        order_data["ordType"], OrderType.LIMIT
                    )

                    # 状态映射
                    status_map = {
                        "live": OrderStatus.NEW,
                        "partially_filled": OrderStatus.PARTIALLY_FILLED,
                    }
                    status = status_map.get(order_data["state"], OrderStatus.NEW)

                    # 安全地转换数值字段（OKX可能返回空字符串）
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
                        quantity=safe_float(order_data["sz"], 0),
                        price=safe_float(order_data.get("px", 0), 0),
                    )
                    order.order_id = order_id
                    order.status = status
                    order.filled_qty = safe_float(order_data.get("accFillSz", 0))
                    order.avg_price = safe_float(order_data.get("avgPx", 0))
                    order.create_time = datetime.fromtimestamp(
                        int(order_data["cTime"]) / 1000
                    )

                    self.orders[order_id] = order
                    logger.info(f"加载未成交订单: {order}")
            else:
                logger.error(f"获取未成交订单失败: {response}")
        except Exception as e:
            logger.error(f"获取未成交订单异常: {e}")

    async def _connect(self):
        """建立WebSocket连接"""
        try:
            # 连接私有频道
            self.ws = await websockets.connect(self.ws_url)

            # 登录认证
            timestamp = str(int(time.time()))
            sign = self._generate_signature(timestamp, "GET", "/users/self/verify", "")

            login_msg = {
                "op": "login",
                "args": [
                    {
                        "apiKey": self.api_key,
                        "passphrase": self.passphrase,
                        "timestamp": timestamp,
                        "sign": sign,
                    }
                ],
            }

            await self.ws.send(json.dumps(login_msg))

            # 等待登录响应
            response = await self.ws.recv()
            data = json.loads(response)

            if data.get("event") == "login" and data.get("code") == "0":
                logger.info("OKX WebSocket登录成功")
                self.connected = True

                # 订阅账户频道
                await self._subscribe_channels()

                # 启动消息监听
                self._listen_task = asyncio.create_task(self._listen())

                # 启动ping保活任务
                self._ping_task = asyncio.create_task(self._keep_alive_ping())
            else:
                raise Exception(f"OKX WebSocket登录失败: {data}")

        except Exception as e:
            logger.error(f"连接OKX WebSocket失败: {e}")
            raise

    async def _subscribe_channels(self):
        """订阅私有频道"""
        # 订阅订单频道
        subscribe_msg = {
            "op": "subscribe",
            "args": [
                {"channel": "orders", "instType": "SWAP"},
                {"channel": "account"},
                {"channel": "positions", "instType": "SWAP"},
            ],
        }
        await self.ws.send(json.dumps(subscribe_msg))
        logger.info("已订阅OKX私有频道")

    async def _listen(self):
        """监听WebSocket消息"""
        while self.connected:
            try:
                message = await asyncio.wait_for(self.ws.recv(), timeout=60.0)
                self._last_message_time = time.time()

                # OKX的pong响应是纯字符串"pong"，不是JSON
                if isinstance(message, str) and message == "pong":
                    logger.debug("收到pong响应")
                    continue

                # 尝试解析JSON消息
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    # 如果不是JSON，记录并跳过
                    logger.warning(f"收到非JSON消息: {message}")
                    continue

                await self._handle_message(data)
            except asyncio.TimeoutError:
                # 60秒没有消息，检查连接状态
                logger.warning("60秒未收到消息，可能连接异常")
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
            except Exception as e:
                # 数据处理错误，记录并继续（避免单次错误导致连接中断）
                logger.error(f"处理WebSocket消息失败: {e}")
                await asyncio.sleep(1)

    async def _handle_message(self, data: dict):
        """处理WebSocket消息"""
        # 注意：pong字符串响应已在_listen中处理，这里只处理JSON消息

        # 处理错误消息
        if data.get("event") == "error":
            error_msg = data.get("msg", "Unknown error")
            error_id = data.get("id")
            logger.error(f"收到错误消息: {error_msg}, id={error_id}")

            # 如果错误消息中有id，尝试匹配到pending请求
            if error_id and error_id in self.pending_requests:
                future = self.pending_requests.pop(error_id)
                if not future.done():
                    future.set_result(data)

            # 如果是登录过期，需要重连
            if "login" in error_msg.lower() or "auth" in error_msg.lower():
                if self.connected and not self._reconnecting:
                    logger.warning("登录已过期，需要重新连接")
                    await self._reconnect()
            return

        # 处理订单推送
        if data.get("arg", {}).get("channel") == "orders":
            for order_data in data.get("data", []):
                await self._handle_order_update(order_data)

        # 处理持仓推送
        elif data.get("arg", {}).get("channel") == "positions":
            for pos_data in data.get("data", []):
                await self._handle_position_update(pos_data)

        # 处理账户推送（account频道）
        elif data.get("arg", {}).get("channel") == "account":
            # account频道会频繁推送，只在DEBUG级别记录
            logger.debug(f"收到账户更新: {data.get('eventType', 'unknown')}")
            # 可以在这里处理账户余额变化等

        # 处理订单请求响应
        elif data.get("op") == "order":
            await self._handle_order_response(data)

        # 处理撤单响应
        elif data.get("op") == "cancel-order":
            await self._handle_cancel_response(data)

    async def _handle_order_update(self, order_data: dict):
        """处理订单更新"""
        order_id = order_data["ordId"]

        if order_id in self.orders:
            order = self.orders[order_id]

            # 更新状态
            status_map = {
                "live": OrderStatus.NEW,
                "partially_filled": OrderStatus.PARTIALLY_FILLED,
                "filled": OrderStatus.FILLED,
                "canceled": OrderStatus.CANCELED,
            }
            origin_order = copy.deepcopy(order)
            order.status = status_map.get(order_data["state"], OrderStatus.REJECTED)
            order.filled_qty = float(order_data.get("accFillSz", 0))
            order.avg_price = float(order_data.get("avgPx", 0))

            logger.debug(f"{origin_order}: 订单状态更新 -> {order}")

    async def _handle_position_update(self, pos_data: dict):
        """
        处理持仓更新

        OKX的pos字段表示持仓张数（正数=多头，负数=空头）
        - 例如：pos=100 表示持有100张多头合约
        - 换算成币数：币数 = 张数 * ctVal
        """
        inst_id = pos_data["instId"]
        symbol = self._convert_symbol_back(inst_id)
        qty = float(pos_data["pos"])  # 持仓张数
        self.positions[symbol] = qty

    async def _handle_order_response(self, data: dict):
        """处理下单响应"""
        request_id = data.get("id")
        if request_id and request_id in self.pending_requests:
            future = self.pending_requests.pop(request_id)
            if not future.done():
                future.set_result(data)

    async def _handle_cancel_response(self, data: dict):
        """处理撤单响应"""
        request_id = data.get("id")
        if request_id and request_id in self.pending_requests:
            future = self.pending_requests.pop(request_id)
            if not future.done():
                future.set_result(data)

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            logger.info(f"{order}: 开始下单")
            # 转换symbol格式
            inst_id = self._convert_symbol(order.symbol)

            # 生成请求ID（OKX要求id必须是字符串，使用时间戳+计数器确保唯一性）
            self._request_id_counter += 1
            timestamp_ms = int(time.time() * 1000)
            request_id = f"{timestamp_ms}{self._request_id_counter % 10000:04d}"

            args = {
                "instId": inst_id,
                "tdMode": "cross",
                "side": "buy" if order.side == OrderSide.BUY else "sell",
                "sz": str(order.quantity),
            }

            # 处理订单类型
            if order.order_type == OrderType.MARKET:
                args["ordType"] = "market"
            elif order.order_type == OrderType.LIMIT:
                args["ordType"] = "limit"
                args["px"] = str(order.price)
            elif order.order_type == OrderType.MAKER_ONLY:
                args["ordType"] = "post_only"
                args["px"] = str(order.price)

            # 构造请求
            request = {
                "id": request_id,
                "op": "order",
                "args": [args],
            }

            # 创建Future等待响应
            future = asyncio.Future()
            self.pending_requests[request_id] = future

            # 发送请求
            await self.ws.send(json.dumps(request))

            # 等待响应
            response = await asyncio.wait_for(future, timeout=30)

            if response.get("code") == "0" and response.get("data"):
                result = response["data"][0]
                order.order_id = result["ordId"]
                order.status = OrderStatus.NEW
                order.create_time = datetime.now()

                # 缓存订单
                self.orders[order.order_id] = order

                logger.info(f"{order}: 下单成功")
            else:
                error_code = response.get("code", "unknown")
                error_msg = response.get("msg", "未知错误")
                logger.error(
                    f"{order}: 下单失败, code={error_code}, msg={error_msg}, response={response}"
                )
                order.status = OrderStatus.REJECTED

            return order

        except asyncio.TimeoutError:
            logger.error(f"{order}: 下单超时")
            self.pending_requests.pop(request_id, None)
            order.status = OrderStatus.REJECTED
            return order
        except Exception as e:
            logger.error(f"{order}: 下单失败, 错误: {e}")
            self.pending_requests.pop(request_id, None)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            if order_id not in self.orders:
                logger.warning(f"{order_id}: 订单不存在, 可能已取消或未下单")
                return True

            inst_id = self._convert_symbol(symbol)
            # 生成请求ID（OKX要求id必须是字符串，使用时间戳+计数器确保唯一性）
            self._request_id_counter += 1
            timestamp_ms = int(time.time() * 1000)
            request_id = f"{timestamp_ms}{self._request_id_counter % 10000:04d}"

            request = {
                "id": request_id,
                "op": "cancel-order",
                "args": [
                    {
                        "instId": inst_id,
                        "ordId": order_id,
                    }
                ],
            }

            # 创建Future等待响应
            future = asyncio.Future()
            self.pending_requests[request_id] = future

            # 发送请求
            await self.ws.send(json.dumps(request))

            # 等待响应
            response = await asyncio.wait_for(future, timeout=30.0)

            success = response.get("code") == "0"
            if success:
                logger.info(f"{symbol} {order_id} : 取消订单成功")
                order = self.orders.get(order_id)
                order.status = OrderStatus.CANCELED
                order.update_time = datetime.now()
                self.orders.pop(order_id, None)

            return success
        except Exception as e:
            logger.error(f"{symbol} {order_id} : 取消订单失败, 错误: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        # 从缓存获取
        if order_id in self.orders:
            return self.orders[order_id].status

        return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        # 从缓存返回（通过WebSocket推送实时更新）
        return {k: v for k, v in self.positions.items() if abs(v) > 1e-8}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        # 从缓存获取（由market data source更新）
        return self.prices.get(symbol, 0.0)

    def update_price(self, symbol: str, price: float):
        """更新价格缓存（由market data source调用）"""
        self.prices[symbol] = price

    def _convert_symbol(self, symbol: str) -> str:
        """BTCUSDT -> BTC-USDT-SWAP"""
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    def _convert_symbol_back(self, inst_id: str) -> str:
        """BTC-USDT-SWAP -> BTCUSDT"""
        parts = inst_id.split("-")
        if len(parts) >= 2:
            return f"{parts[0]}{parts[1]}"
        return inst_id

    async def _keep_alive_ping(self):
        """保持连接活跃（每25秒发送一次ping）"""
        while self.connected:
            try:
                await asyncio.sleep(25)

                # 发送ping
                ping_msg = "ping"
                await self.ws.send(ping_msg)
                logger.info("发送ping保活")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"发送ping失败, 错误: {e}")
                if self.connected and not self._reconnecting:
                    await self._reconnect()
                break

    async def _reconnect(self):
        """重新连接（指数退避重试）"""
        if self._reconnecting:
            return

        self._reconnecting = True
        logger.info("尝试重新连接OKX WebSocket...")

        retry_count = 0
        max_retries = 5

        while retry_count < max_retries and self.connected:
            try:
                # 关闭旧连接
                if self.ws:
                    await self.ws.close()

                if self._listen_task:
                    self._listen_task.cancel()

                if self._ping_task:
                    self._ping_task.cancel()

                # 等待一段时间（指数退避）
                wait_time = min(5 * (2**retry_count), 60)
                logger.info(f"等待 {wait_time} 秒后重连...")
                await asyncio.sleep(wait_time)

                # 重新连接
                await self._connect()

                # 重连后重新加载订单和持仓（断线期间可能有变化）
                await self._load_existing_orders_and_positions()

                logger.info("OKX WebSocket重连成功")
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

        # 取消所有任务
        if self._listen_task:
            self._listen_task.cancel()

        if self._ping_task:
            self._ping_task.cancel()

        logger.info("OKX WebSocket已断开")

    def get_executor_name(self) -> str:
        return "OKX WebSocket" + (" Testnet" if self.testnet else "")
