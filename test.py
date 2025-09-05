"""Test script for proxy connection and API requests."""

# -*- coding: utf-8 -*-
# @Author: yinqiang
# @Date:   2025-09-05 10:00:00
# @Last Modified by:   yinqiang
# @Last Modified time: 2025-09-05 10:00:00

import socket

import requests


# 该函数用于测试本地代理服务器（127.0.0.1:7890）是否可以连接。
# 它通过创建一个TCP socket，尝试在5秒内连接到指定的IP和端口。
# 如果连接成功（connect_ex返回0），则返回True，表示代理可用；
# 如果连接失败或发生异常，则返回False，表示代理不可用。
def test_proxy_connection():
    """测试代理连接是否可用"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex(("127.0.0.1", 7890))
        sock.close()
        return result == 0
    except:
        return False


url = "https://open-api-v4.coinglass.com/api/futures/open-interest/history?exchange=Bybit&symbol=BTCUSDT&interval=1h&unit=usd"

headers = {"accept": "application/json", "CG-API-KEY": "2utMv6a17F5tzPx3nfNt2seaKBa"}

proxy = "http://127.0.0.1:7890"
proxies = {
    "http": proxy,
    "https": proxy,
}

# 测试代理连接
if not test_proxy_connection():
    print("警告: 代理服务器连接失败，将不使用代理")
response = requests.get(url, headers=headers, proxies=proxies)

print(response.text)
