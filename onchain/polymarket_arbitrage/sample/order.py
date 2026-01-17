from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType, MarketOrderArgs
from py_clob_client.order_builder.constants import BUY
from py_clob_client.clob_types import TradeParams
import time
import sys
import os

# 设置代理（在导入 requests 之前设置环境变量）
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_config import (
    POLY_PRIVATE_KEY,
    PROXY_ADDRESS,
)

token_id = (
    "102559817034631022221500208641784929295731053857601013029449249654006364919935"
)

poly_key = POLY_PRIVATE_KEY
proxy_address = PROXY_ADDRESS

host = "https://clob.polymarket.com"
chain_id = 137


### Initialization of a client that trades directly from an EOA.
# client = ClobClient(host, key=poly_key, chain_id=chain_id, signature_type=2)
client = ClobClient(
    host, key=poly_key, chain_id=chain_id, signature_type=1, funder=proxy_address
)

client.set_api_creds(client.create_or_derive_api_creds())

order_args = MarketOrderArgs(
    token_id=token_id,
    amount=40.00,
    side=BUY,
)
signed_order = client.create_market_order(order_args)

timestamp = int(time.time()) - 1
print(timestamp)
resp = client.post_order(signed_order, OrderType.FAK)
print(resp)
trades = client.get_trades(TradeParams(asset_id=token_id, after=timestamp))
print(trades)
