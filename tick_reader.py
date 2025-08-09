from crypto import MarketDataReader, Depth, Trade, Fast
import datetime as dt
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd


CEX_DATA_DIR = "/nas/crypto/spider"


def get_reader(alias, date: dt.datetime, server, suffix=""):
    date_str = date.strftime("%Y-%m-%d")
    path = f"{CEX_DATA_DIR}/{server}/{alias}/{date_str}{suffix}.bin"
    return MarketDataReader(path)


class CexReader:
    def __init__(
        self,
        start_date: dt.datetime,
        end_date: dt.datetime,
        alias: str,
        server="binance",
    ) -> None:
        self.alias = alias
        self.readers: list[MarketDataReader] = []
        self.idx = 0
        delta = dt.timedelta(days=1)
        d = start_date
        while d < end_date:
            reader = get_reader(alias, d, server)
            self.readers.append(reader)
            d += delta
        print(f"inited reader {alias}")

    def read(self):
        if self.idx >= len(self.readers):
            return None
        try:
            data = self.readers[self.idx].read()
            return data.clone()
        except IOError:  # read end of the data
            self.idx += 1
            return self.read()

    def peek(self):
        if self.idx >= len(self.readers):
            return float("inf")
        data = self.readers[self.idx].peek()
        if data != float("inf"):  # end of current reader
            return data
        else:
            self.idx += 1
            return self.peek()

    def seek(self, timestamp):
        while self.idx < len(self.readers):
            self.readers[self.idx].seek(timestamp)
            if self.readers[self.idx].peek() == float("inf"):
                self.idx += 1
                continue
            return


fig = make_subplots(specs=[[{"secondary_y": True}]])


def cex_read(
    start_date, end_date, alias="binance_swap_ethusdt", server="binance", y_cnt=0
):
    depth_list = []
    fast_list = []
    reader = CexReader(start_date, end_date, alias, server)
    print(reader.seek(datetime.timestamp(start_date)))
    end_timestamp = datetime.timestamp(end_date)
    while (local_timestamp := reader.peek()) != float(
        "inf"
    ) and local_timestamp < end_timestamp:
        data = (
            reader.read()
        )  # data is only valid until next call of read, call data.clone() if you want to keep it
        if isinstance(data, Depth):
            depth_list.append(
                [
                    data.timestamp,
                    data.bid_prices[0],
                    data.bid_amounts[0],
                    data.ask_prices[0],
                    data.ask_amounts[0],
                ]
            )
        elif isinstance(data, Trade):
            pass
        elif isinstance(data, Fast):
            # fast_list.append([data.timestamp, data.mid])
            fast_list.append([data.exchange_timestamp, data.mid])
            pass
    # df=pd.DataFrame(depth_list, columns=['time', 'bid_price', 'bid_amount', 'ask_price', 'ask_amount'])
    df = pd.DataFrame(fast_list, columns=["time", "mid_price"])
    df["time"] = pd.to_datetime(df["time"] * 10**9) + pd.Timedelta(hours=8)

    # Normalize bid and ask prices to compare percentage changes
    # df['normalized_bid'] = (df['bid_price'] / df['bid_price'].iloc[0]) * 100
    # df['normalized_ask'] = (df['ask_price'] / df['ask_price'].iloc[0]) * 100
    df["normalized_mid"] = (df["mid_price"] / df["mid_price"].iloc[0]) * 100

    # # Add percentage change traces to the plot
    # fig.add_trace(go.Scatter(name=alias + '_bid',
    #                          x=df['time'],
    #                          y=df['normalized_bid'],
    #                          mode='lines',
    #                         #  marker_symbol='triangle-up-dot',
    #                          text=df['bid_price'],
    #                          yaxis='y1'))

    # fig.add_trace(go.Scatter(name=alias + '_ask',
    #                          x=df['time'],
    #                          y=df['normalized_ask'],
    #                          mode='lines',
    #                         #  marker_symbol='triangle-down-dot',
    #                          text=df["ask_price"],
    #                          yaxis='y1'))

    fig.add_trace(
        go.Scatter(
            name=alias + "_mid",
            x=df["time"],
            y=df["normalized_mid"],
            mode="lines",
            #  marker_symbol='triangle-up-dot',
            text=df["mid_price"],
        )
    )

    # # Calculate percentage change in bid and ask prices
    # df['percentage_change_bid'] = df['normalized_bid'].pct_change() * 100
    # df['percentage_change_ask'] = df['normalized_ask'].pct_change() * 100

    # # Add percentage change traces to the plot
    # fig.add_trace(go.Scatter(name=alias + '_bid_pct_change',
    #                          x=df['time'],
    #                          y=df['percentage_change_bid'],
    #                          mode='lines',
    #                          marker_symbol='triangle-up-dot',
    #                          text=df['bid_amount'],
    #                          yaxis='y1'))

    # fig.add_trace(go.Scatter(name=alias + '_ask_pct_change',
    #                          x=df['time'],
    #                          y=df['percentage_change_ask'],
    #                          mode='lines',
    #                          marker_symbol='triangle-down-dot',
    #                          text=df["ask_amount"],
    #                          yaxis='y1'))


alias_list = [
    "binance_spot_btc_usdt",
    "binance_spot_eth_usdt",
    "binance_spot_sol_usdt",
    "binance_spot_bnb_usdt",
    "binance_swap_btcusdt",
    "binance_swap_ethusdt",
    "binance_swap_solusdt",
    "binance_swap_bnbusdt",
]
start_date = datetime.strptime("2024-12-19 10:20:00", "%Y-%m-%d %H:%M:%S")
end_date = datetime.strptime("2024-12-19 10:20:01", "%Y-%m-%d %H:%M:%S")
for index, alias in enumerate(alias_list):
    cex_read(start_date, end_date, alias=alias, y_cnt=index + 1)
fig.show()
fig.write_html("test.html")
