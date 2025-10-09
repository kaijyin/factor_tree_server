import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os
import numpy as np
import pytz


def plot_enhanced_orderbook_analysis():
    """
    Enhanced visualization of orderbook data with trading points
    """
    # Data paths and token ID
    dir_path = "/home/yinqiang/code/factor_tree_server/onchain/polymarket_arbitrage/logs/ab_data"
    token_ids = [
        # "10964880356586371509627424193260110238841722752459021743905512393255001826362",
        # "6731672914811391795438806354322485363887145514694986405377525968283720007831"
        # "105847263454946327737687283266380878713354667338742005810055567308508297355656"
        # "52781974267757513208547126928980150544779427922287289124195219747467164384444"
        # "10460993529314682846194849380478084208165145715329731362493798618583708958408"
        # "42185264129358743733266443689980709046472192763657799244287003182004174514936"
        # "100509225571969116307196534687138016539347908156222813706767963867848749941806"
        # "98306065864638829866278452022078835656143613346812691083126291177204679128538"
        # "51368700877288855904783961844663208506795626388492096171474953969475584417510"
        # "59190745935724500959138711795217875867337011418616318172358556033437613799784"
        # "95250667362465501049501506168081516265161280949691323817563674674960239401307"
        # "90772587510105483598797313531854523368081396793400919342163553378677755154437"
        # "81296325947737833599635206753572990896077953162929402502132907031221105478868"
        # "79955688317292010090984027956772170751477207139330098774699780919860896763640"
        # "541144301783956466035734244898612394269639270517939302583958672229603269282"
        # "5421163020988699683890245964764455183078299597913981187375191946281722160414"
        # "115146189824297313707164513668288002288570523021712184434704626841159762604010"
        # "4867260743205094845013437951180071096640844179069522315412373976267637752050"
        # "95250667362465501049501506168081516265161280949691323817563674674960239401307"
        # "90772587510105483598797313531854523368081396793400919342163553378677755154437"
        # "81296325947737833599635206753572990896077953162929402502132907031221105478868"
        # "79955688317292010090984027956772170751477207139330098774699780919860896763640"
        # "541144301783956466035734244898612394269639270517939302583958672229603269282"
        # "5421163020988699683890245964764455183078299597913981187375191946281722160414"
        # "37941357739769460609493997767765829741909450693334356844815642832557154008751"
        #         "mlb-chc-mil-2025-10-04": {
        #     "mlb-chc-mil-2025-10-04": [
        # "100147048725319249455559461107573839106441968055651039542407753996097028921440",
        # "26207320991054181067051884694840036225524558200687598678378132069286612090887",
        # ],
        # "mlb-chc-mil-2025-10-04-spread-home-1pt5": [
        # "8044580626150387893642502514027772675959934568296481222910215427808952419400",
        # "44930671182532786660132466075942695444440695169034933465309051504914396163284",
        # ],
        # "mlb-chc-mil-2025-10-04-total-7pt5": [
        # "26601699623700864656354215443275535121654542239120487708416163817683274071853",
        # "58706852393879642460608642971145023381893379850011843878789398749580750377364",
        # ],
        # },
        # "mlb-nyy-tor-2025-10-04": {
        #     "mlb-nyy-tor-2025-10-04": [
        # "42477636210641953174215472929229237615606391769254409317223036376484940724788",
        # "57146412671867322946744032137474438179046765145283939207703973808345567073032",
        # ],
        # "mlb-nyy-tor-2025-10-04-total-7pt5": [
        # "69493494167602274853110790503422302190323856928503450696044680595680502900698",
        # "31492220453255826735438169130815416012979992206281572825678288369866689773476",
        # ],
        # "mlb-nyy-tor-2025-10-04-spread-home-1pt5": [
        # "8789753569268917287639730308725363692836389349138807831304209077385859652273",
        # "72531054383563251401383239460799539148740104618366618719923996584573230809826",
        # ],
        # },
        # "mlb-det-sea-2025-10-04": {
        # "mlb-det-sea-2025-10-04": [
        # "5633765972033964655275902368561145711285591988828537608401049256401472509286",
        # "28759788737414463160336381877132339711766539709296820725319909544224447910907",
        # ],
        # "mlb-det-sea-2025-10-04-spread-home-1pt5": [
        # "43455420075117244076227737614593855998712941995317476369563079893382624002117",
        # "110380286648723975581924500554648807181365130890689782134018489234796657371644",
        # ],
        # "mlb-det-sea-2025-10-04-total-7pt5": [
        # "36733202673554557478962868615042273785787282705904034742431637399315502383846",
        # "9868078633505131286262253243280824161842548366390464255251636632324106796786",
        # "98775073924345141807959849038638998894506446045110644646254183793502890004910",
        # "56646628905326522147224335044221621963796891985427506525906651439181629945184",
        # "17787898615945523893776653810057373334098686515613177580132863982007299835402",
        # "7411363018045433213933430722609660984039709672589871156586147729351626667053",
        #     ],
        "eth-up-or-down-15m-1759980600__110340777040447796128429801148081260831824839470346451475368614613317787266425",
        # },
    ]

    for token_id in token_ids:

        # Load orderbook data
        df = pd.read_parquet(os.path.join(dir_path, f"{token_id}.parquet"))

        # Load trade history data
        # trade_history_df = pd.read_parquet(
        #     os.path.join(dir_path, "arbitrage_trades.parquet")
        # )
        # trade_history_df = trade_history_df[trade_history_df["token_id"] == token_id]
        # trade_history_df["timestamp"] = (trade_history_df["timestamp"]).astype(int)
        trade_history_df = pd.DataFrame()

        # Convert timestamps to datetime and convert to Beijing time
        utc_timezone = pytz.UTC
        beijing_timezone = pytz.timezone("Asia/Shanghai")

        df["datetime"] = pd.to_datetime(
            df["timestamp"], unit="ms", utc=True
        ).dt.tz_convert(beijing_timezone)
        # trade_history_df["datetime"] = pd.to_datetime(
        #     trade_history_df["timestamp"], unit="ms", utc=True
        # ).dt.tz_convert(beijing_timezone)

        # Calculate spreads
        df["spread_abs"] = df["ask_1_price"] - df["bid_1_price"]
        df["spread_pct"] = (df["spread_abs"] / df["bid_1_price"]) * 100
        df["mid_price"] = (df["ask_1_price"] + df["bid_1_price"]) / 2

        # Create comprehensive visualization
        fig = plt.figure(figsize=(16, 12))

        # Main price chart (top 60% of figure)
        ax1 = plt.subplot2grid((3, 2), (0, 0), colspan=2, rowspan=2)

        # Plot bid/ask prices
        ax1.plot(
            df["datetime"],
            df["bid_1_price"],
            label="Best Bid",
            color="green",
            alpha=0.8,
            linewidth=1,
        )
        ax1.plot(
            df["datetime"],
            df["ask_1_price"],
            label="Best Ask",
            color="red",
            alpha=0.8,
            linewidth=1,
        )
        ax1.plot(
            df["datetime"],
            df["mid_price"],
            label="Mid Price",
            color="blue",
            alpha=0.6,
            linewidth=1,
            linestyle="--",
        )

        # Fill spread area
        ax1.fill_between(
            df["datetime"],
            df["bid_1_price"],
            df["ask_1_price"],
            alpha=0.2,
            color="gray",
            label="Bid-Ask Spread",
        )

        # Mark trading points
        # buy_trades = trade_history_df[trade_history_df["action"] == "BUY"]
        # sell_trades = trade_history_df[trade_history_df["action"] == "SELL"]
        buy_trades = pd.DataFrame()
        sell_trades = pd.DataFrame()

        if not buy_trades.empty:
            ax1.scatter(
                buy_trades["datetime"],
                buy_trades["price"],
                color="blue",
                marker="^",
                s=150,
                label="BUY Trades",
                zorder=5,
                edgecolors="black",
            )
            # Add trade annotations
            for _, trade in buy_trades.iterrows():
                ax1.annotate(
                    f'BUY\n${trade["price"]:.3f}',
                    xy=(trade["datetime"], trade["price"]),
                    xytext=(10, 20),
                    textcoords="offset points",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7
                    ),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
                )

        if not sell_trades.empty:
            ax1.scatter(
                sell_trades["datetime"],
                sell_trades["price"],
                color="orange",
                marker="v",
                s=150,
                label="SELL Trades",
                zorder=5,
                edgecolors="black",
            )
            # Add trade annotations
            for _, trade in sell_trades.iterrows():
                ax1.annotate(
                    f'SELL\n${trade["price"]:.3f}',
                    xy=(trade["datetime"], trade["price"]),
                    xytext=(10, -30),
                    textcoords="offset points",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7
                    ),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
                )

        ax1.set_ylabel("Price ($)")
        ax1.set_title(
            f"Token Price Movement & Trading Activity\nToken ID: {token_id[:30]}...",
            fontsize=14,
            fontweight="bold",
        )
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

        # Spread analysis (bottom left)
        ax2 = plt.subplot2grid((3, 2), (2, 0))
        ax2.plot(df["datetime"], df["spread_abs"], color="purple", linewidth=1)
        ax2.fill_between(df["datetime"], 0, df["spread_abs"], alpha=0.3, color="purple")

        # Mark trade times on spread chart
        for _, trade in trade_history_df.iterrows():
            ax2.axvline(
                x=trade["datetime"],
                color="red" if trade["action"] == "SELL" else "blue",
                alpha=0.7,
                linestyle="--",
                linewidth=2,
            )

        ax2.set_ylabel("Spread ($)")
        ax2.set_xlabel("Time")
        ax2.set_title("Bid-Ask Spread (Absolute)", fontsize=12)
        ax2.grid(True, alpha=0.3)

        # Format x-axis for all subplots - English time format
        for ax in [ax1, ax2]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        plt.tight_layout()

        # Print comprehensive statistics
        print("=" * 60)
        print("订单簿与交易分析")
        print("=" * 60)
        start_time = df["datetime"].min().strftime("%Y年%m月%d日 %H:%M:%S")
        end_time = df["datetime"].max().strftime("%Y年%m月%d日 %H:%M:%S")
        print(f"数据时间范围: {start_time} 至 {end_time} (北京时间)")
        print(f"总持续时间: {df['datetime'].max() - df['datetime'].min()}")
        print(f"总数据点数: {len(df):,}")

        print("\n" + "=" * 30 + " 交易汇总 " + "=" * 30)
        print(f"总交易数: {len(trade_history_df)}")
        print(f"买入交易: {len(buy_trades)}")
        print(f"卖出交易: {len(sell_trades)}")

        if not trade_history_df.empty:
            print(
                f"价格范围: ${trade_history_df['price'].min():.4f} - ${trade_history_df['price'].max():.4f}"
            )
            print(f"平均交易价格: ${trade_history_df['price'].mean():.4f}")
            print(f"价格标准差: ${trade_history_df['price'].std():.4f}")

        print("\n" + "=" * 30 + " 订单簿统计 " + "=" * 30)
        print(
            f"买价范围: ${df['bid_1_price'].min():.4f} - ${df['bid_1_price'].max():.4f}"
        )
        print(
            f"卖价范围: ${df['ask_1_price'].min():.4f} - ${df['ask_1_price'].max():.4f}"
        )
        print(
            f"中间价范围: ${df['mid_price'].min():.4f} - ${df['mid_price'].max():.4f}"
        )

        print("\n" + "=" * 30 + " 价差分析 " + "=" * 30)
        print(f"平均价差: ${df['spread_abs'].mean():.4f}")
        print(f"中位数价差: ${df['spread_abs'].median():.4f}")
        print(f"最大价差: ${df['spread_abs'].max():.4f}")
        print(f"最小价差: ${df['spread_abs'].min():.4f}")
        print(f"价差标准差: ${df['spread_abs'].std():.4f}")

        print(f"\n平均价差百分比: {df['spread_pct'].mean():.2f}%")
        print(f"中位数价差百分比: {df['spread_pct'].median():.2f}%")
        print(f"最大价差百分比: {df['spread_pct'].max():.2f}%")
        print(f"最小价差百分比: {df['spread_pct'].min():.2f}%")

        # Market efficiency metrics
        tight_spread_threshold = df["spread_pct"].quantile(0.25)  # Bottom 25%
        wide_spread_threshold = df["spread_pct"].quantile(0.75)  # Top 25%

        tight_spread_pct = (df["spread_pct"] <= tight_spread_threshold).mean() * 100
        wide_spread_pct = (df["spread_pct"] >= wide_spread_threshold).mean() * 100

        print(f"\n市场效率指标:")
        print(
            f"窄价差时段 (≤{tight_spread_threshold:.2f}%): 占总时间的 {tight_spread_pct:.1f}%"
        )
        print(
            f"宽价差时段 (≥{wide_spread_threshold:.2f}%): 占总时间的 {wide_spread_pct:.1f}%"
        )

        # Save the enhanced chart
        output_file = f"enhanced_token_analysis_{token_id[:20]}.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"\n图表已保存为: {output_file}")


def analyze_trade_timing(df, trade_history_df):
    """
    Analyze the timing and context of trades relative to spread conditions
    """
    print("\n" + "=" * 30 + " 交易时机分析 " + "=" * 30)

    for _, trade in trade_history_df.iterrows():
        trade_time = trade["timestamp"]

        # Find closest orderbook snapshot
        time_diffs = np.abs(df["timestamp"] - trade_time)
        closest_idx = time_diffs.idxmin()
        closest_ob = df.loc[closest_idx]

        trade_datetime_str = trade["datetime"].strftime("%Y年%m月%d日 %H:%M:%S")
        closest_datetime_str = closest_ob["datetime"].strftime("%Y年%m月%d日 %H:%M:%S")

        print(f"\n{trade['action']} 交易于 {trade_datetime_str} (北京时间):")
        print(f"  交易价格: ${trade['price']:.4f}")
        print(f"  最近订单簿时间: {closest_datetime_str}")
        print(f"  买价: ${closest_ob['bid_1_price']:.4f}")
        print(f"  卖价: ${closest_ob['ask_1_price']:.4f}")
        print(f"  中间价: ${closest_ob['mid_price']:.4f}")
        print(
            f"  价差: ${closest_ob['spread_abs']:.4f} ({closest_ob['spread_pct']:.2f}%)"
        )

        # Analyze trade execution relative to spread
        if trade["action"] == "BUY":
            price_vs_ask = (
                (trade["price"] - closest_ob["ask_1_price"]) / closest_ob["ask_1_price"]
            ) * 100
            print(f"  交易价格相对卖价: {price_vs_ask:+.2f}%")
        else:  # SELL
            price_vs_bid = (
                (trade["price"] - closest_ob["bid_1_price"]) / closest_ob["bid_1_price"]
            ) * 100
            print(f"  交易价格相对买价: {price_vs_bid:+.2f}%")


if __name__ == "__main__":
    plot_enhanced_orderbook_analysis()
    # analyze_trade_timing(df, trades)
