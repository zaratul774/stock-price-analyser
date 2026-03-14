"""
Stock Price Analyser
Pulls historical price data from Yahoo Finance using yfinance,
performs technical analysis with pandas, and prints a summary report
with charts to the terminal.

Usage:
    python analyser.py --tickers AAPL TSLA MSFT
    python analyser.py --tickers NVDA --period 6mo
    python analyser.py --tickers AAPL TSLA --period 1y --compare
"""

import argparse
import logging
from datetime import datetime

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Analysis ──────────────────────────────────────────────────────────────────

VALID_PERIODS = ["1mo", "3mo", "6mo", "1y", "2y", "5y"]


def fetch_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a ticker.

    Args:
        ticker: Stock ticker symbol e.g. 'AAPL'
        period: Time period e.g. '1y', '6mo', '3mo'

    Returns:
        DataFrame with OHLCV columns
    """
    logger.info(f"[{ticker}] Fetching {period} of price data ...")
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker symbol.")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    logger.info(f"[{ticker}] {len(df)} trading days loaded.")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the DataFrame.

    Indicators added:
        - SMA_20  : 20-day simple moving average
        - SMA_50  : 50-day simple moving average
        - EMA_12  : 12-day exponential moving average
        - Daily_Return : Daily percentage return
        - Volatility_20: 20-day rolling volatility (annualised)
    """
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["Daily_Return"] = df["Close"].pct_change() * 100
    df["Volatility_20"] = df["Daily_Return"].rolling(window=20).std() * (252 ** 0.5)
    return df


def compute_summary(ticker: str, df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for a ticker.

    Returns:
        Dict of key metrics
    """
    close = df["Close"].dropna()
    returns = df["Daily_Return"].dropna()

    current_price = close.iloc[-1]
    start_price = close.iloc[0]
    total_return = ((current_price - start_price) / start_price) * 100

    return {
        "ticker":           ticker,
        "period_start":     df.index[0].strftime("%Y-%m-%d"),
        "period_end":       df.index[-1].strftime("%Y-%m-%d"),
        "trading_days":     len(df),
        "current_price":    round(float(current_price), 2),
        "period_high":      round(float(close.max()), 2),
        "period_low":       round(float(close.min()), 2),
        "total_return_pct": round(float(total_return), 2),
        "avg_daily_return": round(float(returns.mean()), 4),
        "best_day_pct":     round(float(returns.max()), 2),
        "worst_day_pct":    round(float(returns.min()), 2),
        "volatility_ann":   round(float(df["Volatility_20"].dropna().iloc[-1]), 2),
        "sma_20":           round(float(df["SMA_20"].dropna().iloc[-1]), 2),
        "sma_50":           round(float(df["SMA_50"].dropna().iloc[-1]), 2),
    }


def print_summary(summary: dict):
    """Print a formatted summary report to the terminal."""
    ticker = summary["ticker"]
    trend = "▲" if summary["total_return_pct"] >= 0 else "▼"
    color = "\033[92m" if summary["total_return_pct"] >= 0 else "\033[91m"
    reset = "\033[0m"

    print(f"\n{'─' * 50}")
    print(f"  {ticker} — Price Analysis Report")
    print(f"  {summary['period_start']} to {summary['period_end']} ({summary['trading_days']} trading days)")
    print(f"{'─' * 50}")
    print(f"  Current Price  : ${summary['current_price']}")
    print(f"  Period High    : ${summary['period_high']}")
    print(f"  Period Low     : ${summary['period_low']}")
    print(f"  Total Return   : {color}{trend} {summary['total_return_pct']}%{reset}")
    print(f"{'─' * 50}")
    print(f"  Avg Daily Return : {summary['avg_daily_return']}%")
    print(f"  Best Day         : +{summary['best_day_pct']}%")
    print(f"  Worst Day        : {summary['worst_day_pct']}%")
    print(f"  Volatility (ann) : {summary['volatility_ann']}%")
    print(f"{'─' * 50}")
    print(f"  SMA 20  : ${summary['sma_20']}")
    print(f"  SMA 50  : ${summary['sma_50']}")

    # Simple trend signal
    if summary["sma_20"] > summary["sma_50"]:
        print(f"  Signal  : \033[92m BULLISH — SMA20 above SMA50\033[0m")
    else:
        print(f"  Signal  : \033[91m BEARISH — SMA20 below SMA50\033[0m")

    print(f"{'─' * 50}\n")


# ── Charting ──────────────────────────────────────────────────────────────────

def plot_ticker(ticker: str, df: pd.DataFrame):
    """
    Plot price with moving averages and daily returns for a single ticker.
    Shows two panels: price + MAs on top, daily returns on bottom.
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )
    fig.suptitle(f"{ticker} — Price Analysis", fontsize=14, fontweight="bold")

    # ── Panel 1: Price + MAs ──
    ax1.plot(df.index, df["Close"], label="Close", color="#2196F3", linewidth=1.5)
    ax1.plot(df.index, df["SMA_20"], label="SMA 20", color="#FF9800", linewidth=1, linestyle="--")
    ax1.plot(df.index, df["SMA_50"], label="SMA 50", color="#F44336", linewidth=1, linestyle="--")
    ax1.plot(df.index, df["EMA_12"], label="EMA 12", color="#4CAF50", linewidth=1, linestyle=":")
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Daily Returns ──
    returns = df["Daily_Return"].fillna(0)
    colors = ["#4CAF50" if r >= 0 else "#F44336" for r in returns]
    ax2.bar(df.index, returns, color=colors, alpha=0.7, width=1)
    ax2.axhline(0, color="white", linewidth=0.5)
    ax2.set_ylabel("Daily Return (%)")
    ax2.grid(True, alpha=0.3)

    # Format x-axis dates
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


def plot_comparison(tickers: list[str], data: dict[str, pd.DataFrame]):
    """
    Plot normalised price comparison for multiple tickers.
    Normalises all prices to 100 at the start so they can be compared directly.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Normalised Price Comparison (base = 100)", fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]

    for i, ticker in enumerate(tickers):
        df = data[ticker]
        close = df["Close"].dropna()
        normalised = (close / close.iloc[0]) * 100
        ax.plot(
            normalised.index, normalised,
            label=ticker,
            color=colors[i % len(colors)],
            linewidth=1.5
        )

    ax.axhline(100, color="white", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Normalised Price (base = 100)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stock Price Analyser",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyser.py --tickers AAPL
  python analyser.py --tickers AAPL TSLA MSFT --period 6mo
  python analyser.py --tickers AAPL TSLA --period 1y --compare
        """
    )

    parser.add_argument(
        "--tickers", nargs="+", metavar="TICKER", required=True,
        help="One or more stock tickers e.g. AAPL TSLA"
    )
    parser.add_argument(
        "--period", default="1y", choices=VALID_PERIODS,
        help="Time period to analyse (default: 1y)"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Show normalised comparison chart for multiple tickers"
    )
    parser.add_argument(
        "--no-charts", action="store_true",
        help="Print summary only, skip charts"
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    tickers = [t.upper() for t in args.tickers]
    data = {}

    for ticker in tickers:
        try:
            df = fetch_data(ticker, args.period)
            df = add_indicators(df)
            data[ticker] = df

            summary = compute_summary(ticker, df)
            print_summary(summary)

            if not args.no_charts:
                plot_ticker(ticker, df)

        except Exception as e:
            logger.error(f"[{ticker}] Failed: {e}")

    # Comparison chart for multiple tickers
    if args.compare and len(data) > 1 and not args.no_charts:
        plot_comparison(list(data.keys()), data)


if __name__ == "__main__":
    main()