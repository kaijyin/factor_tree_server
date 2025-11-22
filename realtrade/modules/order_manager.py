"""订单管理器"""

import asyncio
import logging
from typing import Dict, List

from ..executor.base import IOrderExecutor
from ..core.data_types import Order, OrderSide, OrderType, OrderStatus

logger = logging.getLogger(__name__)


class OrderManager:
    """
    订单管理器（使用订单执行器接口）

    负责执行调仓，管理订单生命周期。
    """

    def __init__(
        self,
        order_executor: IOrderExecutor,
        slippage: float = 0.0001,
        use_limit_order: bool = True,
        limit_order_timeout: int = 30,
    ):
        """
        初始化

        Args:
            order_executor: 订单执行器接口
            slippage: 滑点（默认0.01%）
            use_limit_order: 是否使用限价单
            limit_order_timeout: 限价单超时时间（秒）
        """
        self.order_executor = order_executor
        self.slippage = slippage
        self.use_limit_order = use_limit_order
        self.limit_order_timeout = limit_order_timeout

        logger.info(
            f"订单管理器初始化: 执行器={order_executor.get_executor_name()}, "
            f"滑点={slippage:.4%}, 限价单={'是' if use_limit_order else '否'}"
        )

    async def execute_rebalance(
        self, target_positions: Dict[str, float], current_positions: Dict[str, float]
    ) -> List[Order]:
        """
        执行调仓

        Args:
            target_positions: 目标仓位 {symbol: position}
            current_positions: 当前仓位 {symbol: position}

        Returns:
            订单列表
        """
        orders = []

        # 计算需要调整的仓位
        all_symbols = set(target_positions.keys()) | set(current_positions.keys())

        for symbol in all_symbols:
            target_pos = target_positions.get(symbol, 0.0)
            current_pos = current_positions.get(symbol, 0.0)
            delta = target_pos - current_pos

            if abs(delta) < 0.001:  # 变化太小，忽略
                continue

            try:
                # 获取当前价格
                current_price = await self.order_executor.get_current_price(symbol)

                if current_price == 0:
                    logger.error(f"无法获取价格: {symbol}")
                    continue

                # 创建订单
                order = self._create_order(symbol, delta, current_price)

                # 下单
                order = await self.order_executor.place_order(order)
                orders.append(order)

            except Exception as e:
                logger.error(f"下单失败 {symbol}: {e}")

        # 如果使用限价单，监控订单状态
        if self.use_limit_order and orders:
            asyncio.create_task(self._monitor_limit_orders(orders))

        logger.info(f"调仓完成: 提交 {len(orders)} 个订单")
        return orders

    def _create_order(self, symbol: str, delta: float, current_price: float) -> Order:
        """创建订单"""
        if self.use_limit_order:
            # 限价单
            if delta > 0:  # 买入
                limit_price = current_price * (1 + self.slippage)
                return Order(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    order_type=OrderType.LIMIT,
                    quantity=abs(delta),
                    price=limit_price,
                )
            else:  # 卖出
                limit_price = current_price * (1 - self.slippage)
                return Order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.LIMIT,
                    quantity=abs(delta),
                    price=limit_price,
                )
        else:
            # 市价单
            return Order(
                symbol=symbol,
                side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=abs(delta),
            )

    async def _monitor_limit_orders(self, orders: List[Order]):
        """监控限价单，超时改为市价单"""
        await asyncio.sleep(self.limit_order_timeout)

        for order in orders:
            if order.status == OrderStatus.NEW and order.order_id:
                try:
                    # 查询状态
                    status = await self.order_executor.get_order_status(
                        order.symbol, order.order_id
                    )

                    if status != OrderStatus.FILLED:
                        # 未成交，取消并改为市价单
                        await self.order_executor.cancel_order(
                            order.symbol, order.order_id
                        )

                        market_order = Order(
                            symbol=order.symbol,
                            side=order.side,
                            order_type=OrderType.MARKET,
                            quantity=order.quantity,
                        )
                        await self.order_executor.place_order(market_order)

                        logger.info(f"限价单超时，改为市价单: {order.symbol}")

                except Exception as e:
                    logger.error(f"监控限价单失败 {order.symbol}: {e}")
