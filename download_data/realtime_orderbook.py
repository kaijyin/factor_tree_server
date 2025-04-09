import ccxt
import time
import pandas as pd
from datetime import datetime


def collect_order_book(symbol: str, duration: int, interval: int, output_file: str):
    """
    定期采集订单簿数据并保存到 CSV 文件

    参数:
        symbol: 交易对（如 "BTC/USDT"）
        duration: 采集时长（秒）
        interval: 采集间隔（秒）
        output_file: 保存文件路径
    """
    # 使用 Binance Futures API
    proxy_url = "http://127.0.0.1:7890"  # 如果需要代理，设置代理地址
    exchange = ccxt.binance(
        {
            "enableRateLimit": True,  # 启用速率限制
            "proxies": {
                "http": proxy_url,
                "https": proxy_url,
            },
        }
    )

    data = []
    start_time = time.time()

    while time.time() - start_time < duration:
        order_book = exchange.fetch_order_book(symbol=symbol)

        # 检查 timestamp 是否为 None
        if order_book["timestamp"] is None:
            timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        else:
            timestamp = datetime.utcfromtimestamp(
                order_book["timestamp"] / 1000
            ).strftime("%Y-%m-%d %H:%M:%S")

        bids = order_book["bids"][:5]  # 前 5 档买单
        asks = order_book["asks"][:5]  # 前 5 档卖单

        data.append(
            {
                "timestamp": timestamp,
                "bids": bids,
                "asks": asks,
            }
        )

        print(f"采集时间: {timestamp}, 买单: {bids}, 卖单: {asks}")
        time.sleep(interval)

    # 保存到 CSV 文件
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"订单簿数据已保存到: {output_file}")


if __name__ == "__main__":
    symbol = "BTC/USDT"
    duration = 60  # 采集 60 秒
    interval = 5  # 每 5 秒采集一次
    output_file = "order_book.csv"

    collect_order_book(symbol, duration, interval, output_file)
