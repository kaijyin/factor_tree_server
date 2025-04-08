import pandas as pd
import ccxt
from datetime import datetime, timedelta


def get_btc_data(days=365):
    """
    使用ccxt获取比特币的历史OHLCV数据

    参数:
        days: 获取的历史天数

    返回:
        包含OHLCV数据的DataFrame
    """
    try:
        # 使用Binance交易所API
        proxy_url = "http://127.0.0.1:7890"
        exchange = ccxt.binance(
            {
                "enableRateLimit": True,  # 启用速率限制
                "proxies": {
                    "http": proxy_url,
                    "https": proxy_url,
                },
            }
        )

        # 计算开始时间（从当前时间向前推days天）
        since = int(
            (datetime.now() - timedelta(days=days + 10)).timestamp() * 1000
        )  # 毫秒时间戳

        # 获取日K线数据
        ohlcv = exchange.fetch_ohlcv(
            symbol="BTC/USDT", timeframe="1d", since=since, limit=days
        )

        # 转换为DataFrame
        df = pd.DataFrame(
            ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

        # 将时间戳转换为日期时间格式
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)

        # 确保数据按时间顺序排序
        df.sort_index(inplace=True)

        # 只保留最近的days天数据
        if len(df) > days:
            df = df.iloc[-days:]

        return df

    except Exception as e:
        print(f"获取BTC数据失败: {e}")
        # 如果获取失败，创建一个空的DataFrame并返回
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


# 示例调用
if __name__ == "__main__":
    days = 365  # 获取最近一年的数据
    btc_data = get_btc_data(days)
    print(btc_data.head())
