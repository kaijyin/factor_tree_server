from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType, MarketOrderArgs
from py_clob_client.order_builder.constants import BUY
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_config import (
    POLY_PRIVATE_KEY,
    PROXY_ADDRESS,
)

token_id = (
    "27920639460319698007995410878522247654430337351918852095284845027266428667920"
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

# order_args = MarketOrderArgs(
#     token_id=token_id,
#     amount=1.00,
#     side=BUY,
# )
# signed_order = client.create_market_order(order_args)

# resp = client.post_order(signed_order, OrderType.FAK)
# print(resp)

order = client.get_order(
    "0x478cc01e727a9631421ec94dd4c59a19984f8bad88e78c68f26454500b57fb56"
)
# order = client.get_order(
#     "0xb816482a5187a3d3db49cbaf6fe3ddf24f53e6c712b5a4bf5e01d0ec7b11dabc"
# )
print(order)

# {
#     "errorMsg": "",
#     "orderID": "0x6f290f9e0d0296122c2575d13bfa88fd87bd27f188e7037302b36106315b27a5",
#     "takingAmount": "2.222221",
#     "makingAmount": "0.999999",
#     "status": "matched",
#     "transactionsHashes": [
#         "0x478cc01e727a9631421ec94dd4c59a19984f8bad88e78c68f26454500b57fb56"
#     ],
#     "success": True,
# }
