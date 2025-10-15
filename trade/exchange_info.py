from binance_sdk_derivatives_trading_usds_futures import DerivativesTradingUsdsFutures
from binance_common.configuration import ConfigurationRestAPI

import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_config import BINANCE_API_KEY, BINANCE_API_SECRET


def load_exchange_info() -> dict:
    client = DerivativesTradingUsdsFutures(
        config_rest_api=ConfigurationRestAPI(
            api_key=BINANCE_API_KEY, api_secret=BINANCE_API_SECRET
        )
    )
    return client.rest_api.exchange_information().data().to_dict()


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    symbols_csv = os.path.join(repo_root, "symbols.csv")

    info = load_exchange_info()
    sym_list = info.get("symbols", [])
    sym_map: dict[str, dict] = {s.get("symbol"): s for s in sym_list}

    df = pd.read_csv(symbols_csv)
    # 确保列存在
    for col in ["min_qty", "step_size", "min_nominall"]:
        if col not in df.columns:
            df[col] = None

    # 仅更新 CSV 中已有的合约行
    for idx, row in df.iterrows():
        symbol = str(row.get("symbol")) if "symbol" in df.columns else None
        if not symbol:
            continue
        s = sym_map.get(symbol)
        if not s:
            continue
        filters = {f.get("filterType"): f for f in s.get("filters", [])}
        lot = filters.get("LOT_SIZE", {})
        min_qty = lot.get("minQty")
        step_size = lot.get("stepSize")
        min_notional = (filters.get("MIN_NOTIONAL", {}) or {}).get("notional")

        if min_qty is not None:
            df.at[idx, "min_qty"] = str(min_qty)
        if step_size is not None:
            df.at[idx, "step_size"] = str(step_size)
        if min_notional is not None:
            df.at[idx, "min_nominall"] = str(min_notional)

    df.to_csv(symbols_csv, index=False)


if __name__ == "__main__":
    main()
