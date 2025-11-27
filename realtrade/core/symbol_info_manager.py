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
        ct_val: float = 1.0,  # OKX合约面值，默认1.0（币安为1）
    ):
        self.symbol = symbol
        self.min_notional = min_notional  # 最小下单金额(USDT)
        self.market_min_qty = market_min_qty  # 市价单最小数量（对于OKX是张数）
        self.market_step_size = market_step_size  # 市价单步进（对于OKX是张数）
        self.valid_min_qty = (
            valid_min_qty  # 满足所有约束的最小合法成交量（对于OKX是张数）
        )
        self.ct_val = ct_val  # 合约面值（1张合约 = ctVal个币），OKX需要，币安为1

    def get_valid_min_qty(self, price: float = 0.0) -> float:
        """
        获取满足所有约束的最小合法成交量

        Args:
            price: 价格，默认0.0

        Returns:
            满足所有约束的最小合法成交量
        """
        if price <= 0:
            return self.valid_min_qty
        return self.calculate_quantity(self.min_notional, price)

    def calculate_quantity(self, notional_value: float, price: float) -> float:
        """
        根据下单金额和价格计算合法的成交量（返回张数）

        Args:
            notional_value: 下单金额(USDT)
            price: 价格

        Returns:
            合法的成交量（张数）
            - 对于Binance(ct_val=1): 张数 = 币数
            - 对于OKX(ct_val>1): 张数 = 币数/ct_val
        """
        if price <= 0:
            logger.error(f"{self.symbol}: 价格必须大于0")
            return 0.0

        # 计算基础币数
        base_qty_coins = notional_value / price

        # 确保满足最小金额要求
        if notional_value < self.min_notional:
            logger.warning(
                f"{self.symbol}: 下单金额 {notional_value:.2f} 小于最小金额 {self.min_notional:.2f}"
            )
            base_qty_coins = self.min_notional / price

        # 转换为张数（Binance: ct_val=1, 张数=币数; OKX: ct_val>1, 张数=币数/ct_val）
        base_qty_contracts = base_qty_coins / self.ct_val

        # 以下所有约束都是基于张数的
        min_qty_contracts = self.market_min_qty
        step_size_contracts = self.market_step_size

        # 确保满足最小数量要求（张数）
        if base_qty_contracts < min_qty_contracts:
            base_qty_contracts = min_qty_contracts

        # 向上取整到最近的步进倍数（张数）
        if step_size_contracts > 0:
            steps = math.ceil(base_qty_contracts / step_size_contracts)
            qty_contracts = steps * step_size_contracts
        else:
            qty_contracts = base_qty_contracts

        # 根据步进精度进行舍入（张数）
        if step_size_contracts > 0:
            decimal_places = len(str(step_size_contracts).split(".")[-1])
            qty_contracts = round(qty_contracts, decimal_places)

        logger.info(
            f"{self.symbol}: notional={notional_value:.2f}, price={price:.4f}, "
            f"base_qty_coins={base_qty_coins:.6f}, qty_contracts={qty_contracts:.6f}, "
            f"ctVal={self.ct_val}"
        )

        return qty_contracts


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
                valid_min_qty = float(row.get("valid_min_qty", 0.001))
                ct_val = float(row.get("ct_val", 1.0))  # OKX合约面值，默认1.0
                price = float(row.get("price", 0.0))

                self.symbol_info[symbol] = SymbolInfo(
                    symbol=symbol,
                    min_notional=min_notional,
                    market_min_qty=market_min_qty,
                    market_step_size=market_step_size,
                    valid_min_qty=valid_min_qty,
                    ct_val=ct_val,
                )
                logger.debug(
                    f"成功加载 {symbol} 的交易规则: min_notional={min_notional}, market_min_qty={market_min_qty}, market_step_size={market_step_size}, valid_min_qty={valid_min_qty}, price={price}"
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

    def get_valid_min_qty(self, symbol: str, price: float = 0.0) -> float:
        """
        获取满足所有约束的最小合法成交量

        Args:
            symbol: Symbol名称
            price: 价格

        Returns:
            满足所有约束的最小合法成交量
        """
        info = self.get_symbol_info(symbol)
        if info is None:
            return 0.0
        return info.get_valid_min_qty(price)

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
