"""
Polymarket套利机器人配置文件
"""

# WebSocket配置
WEBSOCKET_CONFIG = {
    "url": "wss://ws-subscriptions-clob.polymarket.com",
    "reconnect_attempts": 5,
    "reconnect_delay": 5.0,
    "ping_interval": 30,
    "ping_timeout": 10
}

# 套利策略配置
ARBITRAGE_CONFIG = {
    "min_profit_threshold": 0.01,  # 最小利润阈值（1%）
    "max_slippage": 0.005,         # 最大滑点（0.5%）
    "confidence_threshold": 0.90,   # 置信度阈值
    "max_position_per_trade": 100,  # 每笔交易最大仓位
}

# 风险管理配置
RISK_CONFIG = {
    "max_daily_trades": 100,       # 每日最大交易次数
    "max_position_size": 10000,    # 最大总仓位
    "max_loss_per_day": 1000,      # 每日最大亏损
    "stop_loss_threshold": 0.05,   # 止损阈值（5%）
}

# 要监控的市场列表
MARKETS_TO_MONITOR = [
    # 美国大选相关市场
    "0x1234567890abcdef1234567890abcdef12345678",  # 示例市场ID
    "0xabcdef1234567890abcdef1234567890abcdef12",
    
    # 体育赛事相关市场
    "0x9876543210fedcba9876543210fedcba98765432",
    
    # 经济事件相关市场
    "0xfedcba0987654321fedcba0987654321fedcba09",
]

# 日志配置
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "polymarket_arbitrage.log",
    "max_size": 10 * 1024 * 1024,  # 10MB
    "backup_count": 5
}

# API配置（如果需要交易功能）
API_CONFIG = {
    "base_url": "https://clob.polymarket.com",
    "api_key": "",  # 从环境变量获取
    "secret_key": "",  # 从环境变量获取
    "passphrase": "",  # 从环境变量获取
    "sandbox": True,  # 是否使用沙盒环境
}

# 数据库配置（用于存储套利记录）
DATABASE_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "polymarket_arbitrage",
    "username": "postgres",
    "password": "",  # 从环境变量获取
}
