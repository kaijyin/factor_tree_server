"""订单管理器"""

import asyncio
import logging
from typing import Dict, List, Optional

from ..executor.base import IOrderExecutor
from ..market.base import IMarketDataSource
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
        market_data_source: Optional[IMarketDataSource] = None,
        use_limit_order: bool = True,
        use_maker_only: bool = True,
        limit_order_timeout: int = 30,
        order_retry_num: int = 3,
        order_timeout: str = "ignore",
    ):
        """
        初始化

        Args:
            order_executor: 订单执行器接口
            symbol_info_manager: Symbol信息管理器
            total_capital: 总资金量(USDT)
            market_data_source: 行情数据源（用于获取最优挂单价）
            use_limit_order: 是否使用限价单
            use_maker_only: 是否只做maker
            limit_order_timeout: 限价单超时时间（秒）
            order_retry_num: 超时或失败重试次数
            order_timeout: 超时处理方式 ("ignore"或"change_market")
        """
        self.order_executor = order_executor
        self.symbol_info_manager = symbol_info_manager
        self.market_data_source = market_data_source
        self.total_capital = total_capital
        self.use_limit_order = use_limit_order
        self.use_maker_only = use_maker_only
        self.limit_order_timeout = limit_order_timeout
        self.order_retry_num = order_retry_num
        self.order_timeout = order_timeout

        if order_timeout not in ["ignore", "change_market"]:
            raise ValueError("order_timeout必须是'ignore'或'change_market'")

        logger.info(
            f"订单管理器初始化: 执行器={order_executor.get_executor_name()}, "
            f"总资金={total_capital:.2f} USDT, "
            f"限价单={'是' if use_limit_order else '否'}, "
            f"只做Maker={'是' if use_maker_only else '否'}, "
            f"超时={limit_order_timeout}秒, "
            f"重试={order_retry_num}次, "
            f"超时策略={order_timeout}"
        )

    async def execute_rebalance(
        self, target_positions: Dict[str, float], current_positions: Dict[str, float]
    ) -> List[Order]:
        """
        执行调仓（并发处理多个symbol）

        Args:
            target_positions: 目标仓位比例 {symbol: position_ratio}，如 {"BTCUSDT": 0.1}
            current_positions: 当前仓位（实际持有的张数） {symbol: quantity}
                - Binance: 张数 = 币数 (ct_val=1)
                - OKX: 张数 = 合约张数 (ct_val>1)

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

        # 收集成功的订单（过滤掉被拒绝的订单和没有order_id的订单）
        orders = []
        orders_to_monitor = []
        for result in results:
            if isinstance(result, Exception):
                # 异常已在 _process_single_symbol 中记录
                continue
            if result is not None:
                orders.append(result)
                if (
                    result.order_id
                    and result.status != OrderStatus.REJECTED
                    and (self.use_limit_order or self.use_maker_only)
                ):
                    orders_to_monitor.append(result)

        # 如果使用限价单或maker_only，监控订单状态
        if orders_to_monitor:
            # 启动监控任务，但不等待
            asyncio.create_task(self._monitor_orders_with_retry(orders_to_monitor))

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
            current_qty: 当前持有张数（Binance: 张数=币数; OKX: 张数=合约张数）

        Returns:
            订单对象，如果不需要调仓则返回None
        """
        try:
            # 直接从market_data_source获取最优挂单价，避免额外网络请求
            if not self.market_data_source:
                logger.error(f"无market_data_source，无法获取最优价格")
                return None

            bid, ask = self.market_data_source.get_best_bid_ask(symbol)

            if bid == 0 or ask == 0:
                logger.error(f"无法获取最优挂单价: {symbol}, bid={bid}, ask={ask}")
                return None

            # 计算目标金额
            target_notional = abs(target_ratio) * self.total_capital  # 目标金额(USDT)

            # 简化逻辑：买入用bid，卖出用ask，平仓用中间价
            if target_ratio > 0:
                # 需要买入，使用bid价（计算和挂单都用bid）
                calc_price = bid
            elif target_ratio < 0:
                # 需要卖出，使用ask价（计算和挂单都用ask）
                calc_price = ask
            else:
                # 平仓，使用中间价
                calc_price = (bid + ask) / 2

            # 计算目标数量
            if target_notional > 0:
                target_qty = self.symbol_info_manager.calculate_quantity(
                    symbol, target_notional, calc_price
                )
            else:
                target_qty = 0

            # 处理做空情况
            if target_ratio < 0:
                target_qty = -target_qty

            # 计算需要调整的数量
            delta_qty = target_qty - current_qty

            if delta_qty == 0:
                logger.info(f"{symbol}: 仓位已平衡,无需调整")
                return None

            # 判断操作类型
            if current_qty == 0 and target_qty != 0:
                action_type = "开仓"
            elif target_qty == 0 and current_qty != 0:
                action_type = "平仓"
            elif (current_qty > 0 and target_qty < 0) or (
                current_qty < 0 and target_qty > 0
            ):
                action_type = "反向开仓"
            else:
                action_type = "调整仓位"

            logger.info(
                f"{symbol} [{action_type}]: 目标比例={target_ratio:.4f}, "
                f"目标金额={target_notional:.2f} USDT, "
                f"挂单价格={calc_price:.2f} (bid={bid:.2f}, ask={ask:.2f}), "
                f"目标数量={target_qty:.6f}, "
                f"当前数量={current_qty:.6f}, "
                f"需调整={delta_qty:.6f}"
            )

            # 创建订单并下单，带重试逻辑（不再传递价格，直接在create_order中获取）
            order = await self._place_order_with_retry(symbol, delta_qty)
            return order

        except Exception as e:
            logger.error(f"处理 {symbol} 失败: {e}", exc_info=True)
            return None

    async def _place_order_with_retry(
        self, symbol: str, delta_qty: float
    ) -> Order | None:
        """
        下单并在失败时重试

        Args:
            symbol: 交易对
            delta_qty: 需要调整的数量

        Returns:
            订单对象，失败返回None
        """
        for attempt in range(self.order_retry_num):
            try:
                # 创建订单（内部会获取最新的最优挂单价）
                order = self._create_order(symbol, delta_qty)

                # 下单
                order = await self.order_executor.place_order(order)

                # 检查订单状态
                if order.status == OrderStatus.REJECTED:
                    if self.use_maker_only and attempt < self.order_retry_num - 1:
                        # 可能是因为maker_only导致会立即成交被退回
                        logger.warning(
                            f"{symbol}: 下单被拒绝(可能因为maker_only), "
                            f"重试 {attempt + 1}/{self.order_retry_num}"
                        )
                        # 短暂延迟后重试（最优挂单价会自动更新）
                        await asyncio.sleep(0.5)
                        continue
                    else:
                        logger.error(f"{symbol}: 下单被拒绝，达到最大重试次数")
                        return order

                # 下单成功
                return order

            except Exception as e:
                logger.error(
                    f"{symbol}: 下单失败 (尝试 {attempt + 1}/{self.order_retry_num}): {e}"
                )
                if attempt < self.order_retry_num - 1:
                    await asyncio.sleep(0.5)
                else:
                    return None

        return None

    def _create_order(self, symbol: str, delta_qty: float) -> Order:
        """
        创建订单（直接使用最优挂单价，不使用滑点）

        Args:
            symbol: 交易对
            delta_qty: 需要调整的张数（正数买入，负数卖出）
                - Binance: 张数 = 币数 (ct_val=1)
                - OKX: 张数 = 合约张数 (ct_val>1)

        Returns:
            订单对象（order.quantity 是张数）
        """
        if self.use_limit_order:
            # 获取最优挂单价
            order_price = self._get_best_order_price(symbol, delta_qty > 0)

            # 如果无法获取最优价，抛出异常
            if order_price == 0:
                raise ValueError(f"{symbol}: 无法获取最优挂单价")

            # 决定订单类型
            order_type = (
                OrderType.MAKER_ONLY if self.use_maker_only else OrderType.LIMIT
            )

            if delta_qty > 0:  # 买入
                return Order(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    order_type=order_type,
                    quantity=abs(delta_qty),
                    price=order_price,
                )
            else:  # 卖出
                return Order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=order_type,
                    quantity=abs(delta_qty),
                    price=order_price,
                )
        else:
            # 市价单：也需要根据当前价格调整数量以符合lot size要求
            # 从market_data_source获取当前价格（用于计算）
            if self.market_data_source:
                bid, ask = self.market_data_source.get_best_bid_ask(symbol)
                current_price = (bid + ask) / 2 if bid > 0 and ask > 0 else 0
            else:
                current_price = 0

            if current_price > 0:
                notional_value = abs(delta_qty) * current_price
                quantity = self.symbol_info_manager.calculate_quantity(
                    symbol, notional_value, current_price
                )
                if quantity == 0:
                    raise ValueError(f"{symbol}: 订单金额太小，无法满足最小下单要求")
            else:
                # 无法获取价格时，直接使用数量（可能不符合lot size）
                quantity = abs(delta_qty)

            return Order(
                symbol=symbol,
                side=OrderSide.BUY if delta_qty > 0 else OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=quantity,
            )

    def _get_best_order_price(self, symbol: str, is_buy: bool) -> float:
        """
        获取最优挂单价（买入用bid，卖出用ask）

        Args:
            symbol: 交易对
            is_buy: 是否买入

        Returns:
            最优挂单价
        """
        if not self.market_data_source:
            return 0.0

        bid, ask = self.market_data_source.get_best_bid_ask(symbol)

        if is_buy:
            # 买入使用bid价挂单
            return bid
        else:
            # 卖出使用ask价挂单
            return ask

    async def _monitor_orders_with_retry(self, orders: List[Order]):
        """
        监控订单状态，实现重试逻辑

        Args:
            orders: 订单列表
        """
        # 为每个订单启动独立的监控任务
        tasks = [self._monitor_single_order(order) for order in orders]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _monitor_single_order(self, order: Order):
        """
        监控单个订单

        Args:
            order: 订单对象
        """
        if not order.order_id:
            # 这种情况不应该发生，因为已经在execute_rebalance中过滤了
            # 但为了安全起见，这里记录警告而不是错误
            logger.warning(f"{order.symbol}: 订单没有order_id，跳过监控")
            return

        retry_count = 0

        while retry_count < self.order_retry_num:
            try:
                # 等待超时时间
                await asyncio.sleep(self.limit_order_timeout)

                # 查询订单状态
                status = await self.order_executor.get_order_status(
                    order.symbol, order.order_id
                )

                if status == OrderStatus.FILLED:
                    logger.info(f"{order.symbol}: 订单已成交")
                    return

                # 订单未成交，取消并重试
                logger.warning(
                    f"{order.symbol}: 订单超时未成交 (重试 {retry_count + 1}/{self.order_retry_num})"
                )

                # 取消订单，并检查是否成功
                cancel_success = await self.order_executor.cancel_order(
                    order.symbol, order.order_id
                )

                if not cancel_success:
                    # 取消失败，可能是订单已经成交，再次查询订单状态确认
                    logger.warning(
                        f"{order.symbol}: 取消订单失败，重新查询订单状态确认"
                    )
                    final_status = await self.order_executor.get_order_status(
                        order.symbol, order.order_id
                    )

                    if final_status == OrderStatus.FILLED:
                        # 订单已经成交，不需要重新下单
                        logger.info(
                            f"{order.symbol}: 订单已成交（取消失败但查询显示已成交）"
                        )
                        return
                    elif final_status == OrderStatus.CANCELED:
                        # 订单已经被取消（可能在其他地方被取消）
                        logger.info(f"{order.symbol}: 订单已被取消")
                    else:
                        # 订单状态异常，记录错误但不重新下单
                        logger.error(
                            f"{order.symbol}: 取消失败且订单状态异常: {final_status.value}"
                        )
                        retry_count += 1
                        continue

                # 确认取消成功或订单已成交/已取消，重新下单
                # 使用最新的最优挂单价重新下单（不需要额外获取价格）
                new_order = self._create_order(
                    order.symbol,
                    order.quantity if order.side == OrderSide.BUY else -order.quantity,
                )

                new_order = await self.order_executor.place_order(new_order)

                if new_order.status == OrderStatus.REJECTED:
                    logger.error(f"{order.symbol}: 重新下单失败")
                    retry_count += 1
                    continue

                # 更新订单信息，继续监控
                order.order_id = new_order.order_id
                order.price = new_order.price
                retry_count += 1

            except Exception as e:
                logger.error(f"{order.symbol}: 监控订单失败: {e}")
                retry_count += 1

        # 先取消当前订单
        canceled = await self.order_executor.cancel_order(order.symbol, order.order_id)
        # 达到最大重试次数
        logger.warning(
            f"{order.symbol}: 达到最大重试次数 {self.order_retry_num}, "
            f"超时策略: {self.order_timeout}, "
            f"取消订单结果: {canceled}"
        )
        if self.order_timeout == "change_market":
            # 改用市价单完成交易
            try:
                # 创建市价单
                market_order = Order(
                    symbol=order.symbol,
                    side=order.side,
                    order_type=OrderType.MARKET,
                    quantity=order.quantity,
                )

                await self.order_executor.place_order(market_order)
                logger.info(f"{order.symbol}: 已改用市价单完成交易")

            except Exception as e:
                logger.error(f"{order.symbol}: 改用市价单失败: {e}")

        elif self.order_timeout == "ignore":
            # 停止尝试
            logger.info(f"{order.symbol}: 停止尝试")

    async def _monitor_limit_orders(self, orders: List[Order]):
        """
        旧的监控函数（已废弃，保留以兼容）

        监控限价单，超时改为市价单
        """
        await self._monitor_orders_with_retry(orders)
