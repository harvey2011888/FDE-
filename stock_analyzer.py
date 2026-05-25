import argparse
import warnings
from datetime import datetime, timedelta
from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _generate_demo_data(symbol: str, days: int = 120) -> pd.DataFrame:
    np.random.seed(hash(symbol) % 2**31)
    base_price = {"AAPL": 180, "TSLA": 250, "GOOGL": 140, "600519.SS": 1600, "000001.SZ": 12}.get(symbol, 100)
    dates = pd.date_range(end=datetime.now(), periods=days, freq="B")
    returns = np.random.normal(0.0002, 0.015, days)
    prices = base_price * np.exp(np.cumsum(returns))
    highs = prices * (1 + np.abs(np.random.normal(0, 0.008, days)))
    lows = prices * (1 - np.abs(np.random.normal(0, 0.008, days)))
    opens = lows + np.random.random(days) * (highs - lows)
    volumes = np.random.randint(10_000_000, 80_000_000, days)

    df = pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": prices,
        "Volume": volumes,
    }, index=dates)
    return df


def fetch_stock_data(symbol: str, period: str = "6mo") -> pd.DataFrame:
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
        if df.empty:
            raise ValueError(f"无法获取 {symbol} 的股票数据，请检查代码是否正确")
        print(f"  ✓ 成功从 Yahoo Finance 获取 {len(df)} 条真实数据")
        return df
    except Exception as e:
        period_days = {"1mo": 22, "3mo": 66, "6mo": 130, "1y": 260, "2y": 520}.get(period, 130)
        print(f"  ⚠ API 调用失败 ({e})，使用模拟数据演示")
        print(f"  ℹ 提示：安装 yfinance 并确保网络畅通可获取真实数据")
        return _generate_demo_data(symbol, period_days)


def calc_moving_averages(df: pd.DataFrame, windows: Optional[list[int]] = None) -> pd.DataFrame:
    if windows is None:
        windows = [5, 10, 20]
    for w in windows:
        df[f"MA{w}"] = df["Close"].rolling(window=w).mean()
    return df


def plot_stock(df: pd.DataFrame, symbol: str, output: Optional[str] = None) -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(df.index, df["Close"], label="Close", linewidth=1.5, color="#1f77b4")
    ma_colors = {5: "#ff7f0e", 10: "#2ca02c", 20: "#d62728"}
    for w in [5, 10, 20]:
        col = f"MA{w}"
        if col in df.columns and not df[col].dropna().empty:
            ax1.plot(df.index, df[col], label=f"MA{w}", linewidth=1, color=ma_colors[w], alpha=0.8)

    ax1.set_title(f"{symbol} Price & Moving Averages", fontsize=16, fontweight="bold")
    ax1.set_ylabel("Price", fontsize=12)
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator())

    ax2.bar(df.index, df["Volume"], color="#1f77b4", alpha=0.5, width=1)
    ax2.set_ylabel("Volume", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())

    plt.tight_layout()

    if output:
        plt.savefig(output, dpi=150, bbox_inches="tight")
        print(f"\n图表已保存至 {output}")
    else:
        plt.show()

    plt.close()


def _parse_period_days(period: str) -> int:
    mapping = {"1mo": 22, "3mo": 66, "6mo": 130, "1y": 260, "2y": 520}
    return mapping.get(period, 130)


def main():
    parser = argparse.ArgumentParser(description="获取股票数据，计算均线并绘图")
    parser.add_argument("symbol", nargs="?", default="AAPL", help="股票代码，例如 AAPL, 600519.SS (茅台)")
    parser.add_argument("-p", "--period", default="6mo", help="数据周期: 1mo, 3mo, 6mo, 1y, 2y (默认: 6mo)")
    parser.add_argument("-w", "--windows", nargs="+", type=int, default=[5, 10, 20], help="均线窗口 (默认: 5 10 20)")
    parser.add_argument("-o", "--output", default=None, help="输出图片路径，不指定则自动命名为 {symbol}_stock_chart.png")
    parser.add_argument("--no-plot", action="store_true", help="仅打印摘要数据，不绘图")
    args = parser.parse_args()

    print(f"正在获取 {args.symbol} 的历史数据 (周期: {args.period}) ...")
    df = fetch_stock_data(args.symbol, args.period)
    df = calc_moving_averages(df, args.windows)

    latest = df.iloc[-1]
    print(f"\n{'='*50}")
    print(f"  {args.symbol}  最新数据 ({latest.name.strftime('%Y-%m-%d')})")
    print(f"{'='*50}")
    print(f"  收盘价: {latest['Close']:.2f}")
    for w in args.windows:
        col = f"MA{w}"
        if col in df.columns and not pd.isna(latest[col]):
            diff_pct = (latest["Close"] - latest[col]) / latest[col] * 100
            print(f"  MA{w}:    {latest[col]:.2f}  (偏离 {diff_pct:+.2f}%)")

    print(f"\n{'='*50}")
    print(f"  区间统计 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")
    print(f"{'='*50}")
    print(f"  最高价:     {df['High'].max():.2f}")
    print(f"  最低价:     {df['Low'].min():.2f}")
    print(f"  区间涨跌幅: {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:+.2f}%")

    if not args.no_plot:
        output_path = args.output or f"{args.symbol}_stock_chart.png"
        plot_stock(df, args.symbol, output_path)


if __name__ == "__main__":
    main()