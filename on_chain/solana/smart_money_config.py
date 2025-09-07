#!/usr/bin/env python3
"""
聪明钱识别配置文件
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class SmartMoneyConfig:
    """聪明钱识别配置参数"""

    # ==================== 收益率和胜率要求 ====================
    min_win_rate: float = 0.6  # 最低胜率 (60%)
    min_avg_return: float = 0.1  # 最低平均收益率 (10%)
    min_total_return: float = 0.5  # 最低总收益率 (50%)
    min_sharpe_ratio: float = 1.0  # 最低Sharpe比率
    max_drawdown_threshold: float = -0.3  # 最大回撤阈值 (-30%)

    # ==================== 交易次数要求 ====================
    min_trades: int = 50  # 最少交易次数
    max_trades: int = 1000  # 最多交易次数（避免过于频繁）
    min_winning_trades: int = 30  # 最少盈利交易次数

    # ==================== 资金规模要求 ====================
    min_wallet_value: float = 1000  # 最低钱包价值（USD）
    max_wallet_value: float = 1000000  # 最高钱包价值（USD）
    min_trade_size: float = 100  # 最低单笔交易金额（USD）
    max_trade_size: float = 50000  # 最高单笔交易金额（USD）
    min_total_volume: float = 10000  # 最低总交易量（USD）

    # ==================== 时间要求 ====================
    min_trading_days: int = 30  # 最少交易天数
    max_trading_frequency: float = 10  # 最高日交易频率（次/天）
    min_analysis_period_days: int = 90  # 最少分析周期（天）

    # ==================== 交易特征要求 ====================
    min_uniq_tokens: int = 5  # 最少交易代币种类
    max_rug_pull_ratio: float = 0.1  # 最高rug pull比例 (10%)
    min_hold_time_hours: float = 1  # 最短持仓时间（小时）
    max_hold_time_hours: float = 168  # 最长持仓时间（小时，7天）

    # ==================== 风险控制要求 ====================
    max_consecutive_losses: int = 5  # 最大连续亏损次数
    min_profit_factor: float = 1.5  # 最低盈亏比
    max_volatility: float = 0.5  # 最高波动率

    # ==================== API配置 ====================
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    jupiter_api_url: str = "https://quote-api.jup.ag/v6"
    birdeye_api_url: str = "https://public-api.birdeye.so/public/v1"
    helius_api_url: str = "https://api.helius.xyz/v0"

    # ==================== 请求限制 ====================
    max_requests_per_minute: int = 60  # 每分钟最大请求数
    request_delay: float = 1.0  # 请求间隔（秒）
    max_retries: int = 3  # 最大重试次数

    # ==================== 数据质量要求 ====================
    min_data_quality_score: float = 0.8  # 最低数据质量分数
    max_missing_data_ratio: float = 0.1  # 最高缺失数据比例 (10%)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SmartMoneyConfig':
        """从字典创建配置"""
        return cls(**data)

    def validate(self) -> bool:
        """验证配置参数"""
        errors = []

        # 验证概率参数
        if not 0 <= self.min_win_rate <= 1:
            errors.append(f"min_win_rate 必须在 0-1 之间: {self.min_win_rate}")

        if not 0 <= self.max_rug_pull_ratio <= 1:
            errors.append(f"max_rug_pull_ratio 必须在 0-1 之间: {self.max_rug_pull_ratio}")

        # 验证数值参数
        if self.min_trades <= 0:
            errors.append(f"min_trades 必须大于 0: {self.min_trades}")

        if self.min_wallet_value <= 0:
            errors.append(f"min_wallet_value 必须大于 0: {self.min_wallet_value}")

        if self.min_trade_size <= 0:
            errors.append(f"min_trade_size 必须大于 0: {self.min_trade_size}")

        # 验证逻辑关系
        if self.min_trades > self.max_trades:
            errors.append(f"min_trades 不能大于 max_trades: {self.min_trades} > {self.max_trades}")

        if self.min_wallet_value > self.max_wallet_value:
            errors.append(f"min_wallet_value 不能大于 max_wallet_value: {self.min_wallet_value} > {self.max_wallet_value}")

        if self.min_trade_size > self.max_trade_size:
            errors.append(f"min_trade_size 不能大于 max_trade_size: {self.min_trade_size} > {self.max_trade_size}")

        if errors:
            raise ValueError("配置验证失败:\n" + "\n".join(errors))

        return True


# 预定义配置模板
CONSERVATIVE_CONFIG = SmartMoneyConfig(
    min_win_rate=0.7,
    min_avg_return=0.15,
    min_total_return=0.8,
    min_sharpe_ratio=1.5,
    min_trades=100,
    max_trades=500,
    min_wallet_value=10000,
    max_wallet_value=500000,
    min_trade_size=500,
    max_trade_size=20000,
    min_trading_days=60,
    max_trading_frequency=5,
    min_uniq_tokens=10,
    max_rug_pull_ratio=0.05,
    min_hold_time_hours=2,
    max_hold_time_hours=72
)

MODERATE_CONFIG = SmartMoneyConfig(
    min_win_rate=0.6,
    min_avg_return=0.1,
    min_total_return=0.5,
    min_sharpe_ratio=1.0,
    min_trades=50,
    max_trades=800,
    min_wallet_value=5000,
    max_wallet_value=1000000,
    min_trade_size=200,
    max_trade_size=50000,
    min_trading_days=30,
    max_trading_frequency=8,
    min_uniq_tokens=5,
    max_rug_pull_ratio=0.1,
    min_hold_time_hours=1,
    max_hold_time_hours=168
)

AGGRESSIVE_CONFIG = SmartMoneyConfig(
    min_win_rate=0.55,
    min_avg_return=0.08,
    min_total_return=0.3,
    min_sharpe_ratio=0.8,
    min_trades=30,
    max_trades=1200,
    min_wallet_value=2000,
    max_wallet_value=2000000,
    min_trade_size=100,
    max_trade_size=100000,
    min_trading_days=20,
    max_trading_frequency=12,
    min_uniq_tokens=3,
    max_rug_pull_ratio=0.15,
    min_hold_time_hours=0.5,
    max_hold_time_hours=336
)

# 配置映射
CONFIG_TEMPLATES = {
    "conservative": CONSERVATIVE_CONFIG,
    "moderate": MODERATE_CONFIG,
    "aggressive": AGGRESSIVE_CONFIG
}


def get_config(template: str = "moderate", **kwargs) -> SmartMoneyConfig:
    """
    获取配置

    Args:
        template: 配置模板名称 ("conservative", "moderate", "aggressive")
        **kwargs: 自定义参数

    Returns:
        SmartMoneyConfig: 配置对象
    """
    if template not in CONFIG_TEMPLATES:
        raise ValueError(f"未知的配置模板: {template}. 可用模板: {list(CONFIG_TEMPLATES.keys())}")

    config = CONFIG_TEMPLATES[template]

    # 应用自定义参数
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            raise ValueError(f"未知的配置参数: {key}")

    # 验证配置
    config.validate()

    return config


if __name__ == "__main__":
    # 测试配置
    config = get_config("moderate", min_win_rate=0.65)
    print("配置参数:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")

    print(f"\n配置验证: {'通过' if config.validate() else '失败'}")
