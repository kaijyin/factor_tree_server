"""订单管理器"""

import asyncio
import logging
from typing import Dict, List

from ..executor.base import IOrderExecutor
from ..core.data_types import Order, OrderSide, OrderType, OrderStatus
from ..core.symbol_info_manager import SymbolInfoManager

logger = logging.getLogger(__name__)


class OrderManager:
    """
    订单管理器（使用订单执行器接口）

    负责执行调仓，管理订单生命周期。
    """

    def __init__(
        self,
        order_executor: IOrderExecutor,
        symbol_info_manager: SymbolInfoManager,
        total_capital: float,
        slippage: float = 0.0001,
        use_limit_order: bool = True,
        limit_order_timeout: int = 30,
    ):
        """
        初始化

        Args:
            order_executor: 订单执行器接口
            symbol_info_manager: Symbol信息管理器
            total_capital: 总资金量(USDT)
            slippage: 滑点（默认0.01%）
            use_limit_order: 是否使用限价单
            limit_order_timeout: 限价单超时时间（秒）
        """
        self.order_executor = order_executor
        self.symbol_info_manager = symbol_info_manager
        self.total_capital = total_capital
        self.slippage = slippage
        self.use_limit_order = use_limit_order
        self.limit_order_timeout = limit_order_timeout

        logger.info(
            f"订单管理器初始化: 执行器={order_executor.get_executor_name()}, "
            f"总资金={total_capital:.2f} USDT, "
            f"滑点={slippage:.4%}, 限价单={'是' if use_limit_order else '否'}"
        )

    async def execute_rebalance(
        self, target_positions: Dict[str, float], current_positions: Dict[str, float]
    ) -> List[Order]:
        """
        执行调仓（并发处理多个symbol）

        Args:
            target_positions: 目标仓位比例 {symbol: position_ratio}，如 {"BTCUSDT": 0.1}
            current_positions: 当前仓位（实际持有的币数量） {symbol: quantity}

        Returns:
            订单列表
        """
        # 计算需要调整的仓位
        all_symbols = set(target_positions.keys()) | set(current_positions.keys())

        # 并发处理所有symbol
        tasks = [
            self._process_single_symbol(
                symbol,
                target_positions.get(symbol, 0.0),
                current_positions.get(symbol, 0.0),
            )
            for symbol in all_symbols
        ]

        # 等待所有任务完成
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 收集成功的订单
        orders = []
        for result in results:
            if isinstance(result, Exception):
                # 异常已在 _process_single_symbol 中记录
                continue
            if result is not None:
                orders.append(result)

        # 如果使用限价单，监控订单状态
        if self.use_limit_order and orders:
            asyncio.create_task(self._monitor_limit_orders(orders))

        logger.info(f"调仓完成: 提交 {len(orders)} 个订单")
        return orders

    async def _process_single_symbol(
        self, symbol: str, target_ratio: float, current_qty: float
    ) -> Order | None:
        """
        处理单个symbol的调仓（可并发执行）

        Args:
            symbol: 交易对
            target_ratio: 目标仓位比例
            current_qty: 当前持有数量

        Returns:
            订单对象，如果不需要调仓则返回None
        """
        try:
            # 获取当前价格
            current_price = await self.order_executor.get_current_price(symbol)

            if current_price == 0:
                logger.error(f"无法获取价格: {symbol}")
                return None

            # 计算目标金额和目标数量
            target_notional = abs(target_ratio) * self.total_capital  # 目标金额(USDT)
            target_qty = self.symbol_info_manager.calculate_quantity(
                symbol, target_notional, current_price
            )

            # 处理做空情况
            if target_ratio < 0:
                target_qty = -target_qty

            # 计算需要调整的数量
            delta_qty = target_qty - current_qty

            # 检查变化是否足够大（基于最小下单量）
            symbol_info = self.symbol_info_manager.get_symbol_info(symbol)
            min_qty_threshold = symbol_info.valid_min_qty if symbol_info else 0.001

            if abs(delta_qty) < min_qty_threshold:
                logger.debug(f"{symbol}: 仓位变化太小 ({delta_qty:.6f}), 忽略")
                return None

            logger.info(
                f"{symbol}: 目标比例={target_ratio:.4f}, "
                f"目标金额={target_notional:.2f} USDT, "
                f"目标数量={target_qty:.6f}, "
                f"当前数量={current_qty:.6f}, "
                f"需调整={delta_qty:.6f}"
            )

            # 创建订单
            order = self._create_order(symbol, delta_qty, current_price)

            # 下单
            order = await self.order_executor.place_order(order)
            return order

        except Exception as e:
            logger.error(f"处理 {symbol} 失败: {e}", exc_info=True)
            return None

    def _create_order(
        self, symbol: str, delta_qty: float, current_price: float
    ) -> Order:
        """
        创建订单

        Args:
            symbol: 交易对
            delta_qty: 需要调整的数量（正数买入，负数卖出）
            current_price: 当前价格

        Returns:
            订单对象
        """
        quantity = abs(delta_qty)

        if self.use_limit_order:
            # 限价单
            if delta_qty > 0:  # 买入
                limit_price = current_price * (1 + self.slippage)
                return Order(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    order_type=OrderType.LIMIT,
                    quantity=quantity,
                    price=limit_price,
                )
            else:  # 卖出
                limit_price = current_price * (1 - self.slippage)
                return Order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.LIMIT,
                    quantity=quantity,
                    price=limit_price,
                )
        else:
            # 市价单
            return Order(
                symbol=symbol,
                side=OrderSide.BUY if delta_qty > 0 else OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=quantity,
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
