"""Symbol信息管理器"""

import logging
import pandas as pd
import math
from typing import Dict, Optional, List

logger = logging.getLogger(__name__)


class SymbolInfo:
    """单个Symbol的交易规则信息"""

    def __init__(
        self,
        symbol: str,
        min_notional: float,
        market_min_qty: float,
        market_step_size: float,
        valid_min_qty: float,
    ):
        self.symbol = symbol
        self.min_notional = min_notional  # 最小下单金额(USDT)
        self.market_min_qty = market_min_qty  # 市价单最小数量
        self.market_step_size = market_step_size  # 市价单步进
        self.valid_min_qty = valid_min_qty  # 满足所有约束的最小合法成交量

    def calculate_quantity(self, notional_value: float, price: float) -> float:
        """
        根据下单金额和价格计算合法的成交量

        Args:
            notional_value: 下单金额(USDT)
            price: 价格

        Returns:
            合法的成交量
        """
        if price <= 0:
            logger.error(f"{self.symbol}: 价格必须大于0")
            return 0.0

        # 计算基础数量
        base_qty = notional_value / price

        # 确保满足最小金额要求
        if notional_value < self.min_notional:
            logger.warning(
                f"{self.symbol}: 下单金额 {notional_value:.2f} 小于最小金额 {self.min_notional:.2f}"
            )
            base_qty = self.min_notional / price

        # 确保满足最小数量要求
        if base_qty < self.market_min_qty:
            base_qty = self.market_min_qty

        # 向上取整到最近的步进倍数
        if self.market_step_size > 0:
            steps = math.ceil(base_qty / self.market_step_size)
            qty = steps * self.market_step_size
        else:
            qty = base_qty

        # 使用预计算的最小合法数量
        if self.valid_min_qty is not None and qty < self.valid_min_qty:
            qty = self.valid_min_qty

        # 根据步进精度进行舍入
        if self.market_step_size > 0:
            # 计算小数位数
            decimal_places = len(str(self.market_step_size).split(".")[-1])
            qty = round(qty, decimal_places)

        logger.debug(
            f"{self.symbol}: notional={notional_value:.2f}, price={price:.4f}, "
            f"base_qty={base_qty:.6f}, final_qty={qty:.6f}"
        )

        return qty


class SymbolInfoManager:
    """Symbol信息管理器，负责加载和管理交易规则"""

    def __init__(self, source: str, symbols: Optional[List[str]] = None):
        """
        初始化，从API动态获取交易规则

        Args:
            source: 交易所类型 ("binance" 或 "okx")
            symbols: 需要加载的symbol列表，None表示加载所有
        """
        self.source = source.lower()
        self.symbols = symbols
        self.symbol_info: Dict[str, SymbolInfo] = {}
        self._load_from_api()

    def _load_from_api(self):
        """从API获取Symbol信息"""
        try:
            logger.info(f"从{self.source.upper()} API获取Symbol交易规则...")

            # 动态导入dump_symbols模块的函数
            try:
                import sys
                import os

                # 添加dump_data目录到路径
                dump_data_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    "dump_data",
                )
                if dump_data_dir not in sys.path:
                    sys.path.insert(0, dump_data_dir)

                # 动态导入
                import dump_symbols  # type: ignore

                get_binance_perpetual_symbols = (
                    dump_symbols.get_binance_perpetual_symbols
                )
                get_okx_perpetual_symbols = dump_symbols.get_okx_perpetual_symbols

            except ImportError as e:
                logger.error(f"无法导入dump_symbols模块: {e}")
                raise RuntimeError(
                    "无法导入dump_symbols模块，请确认dump_data/dump_symbols.py存在"
                )

            # 根据source调用对应的函数
            if self.source == "binance":
                df = get_binance_perpetual_symbols()
            elif self.source == "okx":
                df = get_okx_perpetual_symbols()
            else:
                raise ValueError(f"不支持的交易所类型: {self.source}")

            # 如果指定了symbols列表，只加载这些symbol
            if self.symbols is not None:
                df = df[df["symbol"].isin(self.symbols)]
                logger.info(f"筛选出 {len(df)} 个指定的Symbol")

            # 解析DataFrame并创建SymbolInfo对象
            for _, row in df.iterrows():
                symbol = row["symbol"]

                # 处理可能的NaN值
                min_notional = float(row.get("min_notional", 5.0))
                market_min_qty = float(row.get("market_min_qty", 0.001))
                market_step_size = float(row.get("market_step_size", 0.001))
                valid_min_qty = row.get("valid_min_qty")

                # valid_min_qty可能是NaN
                if pd.isna(valid_min_qty):
                    valid_min_qty = market_min_qty
                else:
                    valid_min_qty = float(valid_min_qty)

                self.symbol_info[symbol] = SymbolInfo(
                    symbol=symbol,
                    min_notional=min_notional,
                    market_min_qty=market_min_qty,
                    market_step_size=market_step_size,
                    valid_min_qty=valid_min_qty,
                )

            logger.info(
                f"成功从{self.source.upper()} API加载 {len(self.symbol_info)} 个Symbol的交易规则"
            )

        except Exception as e:
            logger.error(f"从API加载Symbol信息失败: {e}", exc_info=True)
            raise

    def get_symbol_info(self, symbol: str) -> Optional[SymbolInfo]:
        """
        获取Symbol信息

        Args:
            symbol: Symbol名称

        Returns:
            SymbolInfo对象，如果不存在返回None
        """
        info = self.symbol_info.get(symbol)
        if info is None:
            logger.warning(f"未找到 {symbol} 的交易规则信息")
        return info

    def calculate_quantity(
        self, symbol: str, notional_value: float, price: float
    ) -> float:
        """
        计算合法的成交量

        Args:
            symbol: Symbol名称
            notional_value: 下单金额(USDT)
            price: 价格

        Returns:
            合法的成交量，如果计算失败返回0
        """
        info = self.get_symbol_info(symbol)
        if info is None:
            logger.error(f"{symbol}: 无法获取交易规则，无法计算成交量")
            return 0.0

        return info.calculate_quantity(notional_value, price)

    def has_symbol(self, symbol: str) -> bool:
        """检查是否有该Symbol的信息"""
        return symbol in self.symbol_info

    def get_all_symbols(self):
        """获取所有Symbol列表"""
        return list(self.symbol_info.keys())
