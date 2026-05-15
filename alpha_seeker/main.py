"""
Alpha Seeker — entry point.

Usage:
    python main.py [--start 2018-01-01] [--end 2024-01-01] [--top_n 20]
                   [--universe 80] [--freq ME] [--cost_bps 10]

Factor weights (edit here or pass via CLI in future):
    momentum  30%  |  low_vol  20%  |  value  25%  |  quality  25%
"""
import argparse
import sys
import os
import pandas as pd
import yfinance as yf

# Allow importing sibling modules
sys.path.insert(0, os.path.dirname(__file__))

from data import get_sp500_tickers, download_prices, download_fundamentals
from backtest import run_backtest, compute_metrics
from report import print_metrics, plot_results, print_top_holdings


def parse_args():
    p = argparse.ArgumentParser(description="US Stock Alpha Seeker")
    p.add_argument("--start",      default="2018-01-01", help="Backtest start date")
    p.add_argument("--end",        default="2024-12-31", help="Backtest end date")
    p.add_argument("--top_n",      type=int, default=20,  help="Stocks to hold at each rebalance")
    p.add_argument("--universe",   type=int, default=80,  help="How many S&P 500 stocks to consider")
    p.add_argument("--freq",       default="ME",          help="Rebalance frequency: ME=monthly, QE=quarterly")
    p.add_argument("--cost_bps",   type=float, default=10.0, help="One-way transaction cost in bps")
    p.add_argument("--output_dir", default=".",           help="Directory for output chart")
    return p.parse_args()


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("  US Stock Alpha Seeker — Factor Model")
    print("="*60)
    print(f"  Period  : {args.start}  →  {args.end}")
    print(f"  Universe: top {args.universe} S&P 500 stocks")
    print(f"  Hold    : top {args.top_n} stocks  (rebalance: {args.freq})")
    print(f"  Cost    : {args.cost_bps} bps one-way")
    print("="*60 + "\n")

    # 1. Tickers & data
    tickers = get_sp500_tickers(args.universe)

    # Download with 2-year lookback for factor computation
    data_start = pd.Timestamp(args.start) - pd.DateOffset(years=2)
    prices = download_prices(tickers, str(data_start.date()), args.end)

    fundamentals = download_fundamentals(prices.columns.tolist())

    # 2. Benchmark (SPY)
    print("[data] Downloading SPY benchmark...")
    spy_raw = yf.download("SPY", start=data_start, end=args.end,
                          auto_adjust=True, progress=False)
    spy_prices = spy_raw["Close"].squeeze()

    # 3. Run backtest
    print("\n[backtest] Running simulation...")
    result = run_backtest(
        prices=prices,
        fundamentals=fundamentals,
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        rebalance_freq=args.freq,
        cost_bps=args.cost_bps,
    )

    nav = result["nav"]

    # 4. Compute metrics
    port_returns = result["portfolio_returns"]
    spy_aligned = spy_prices.reindex(port_returns.index).ffill()
    spy_returns = spy_aligned.pct_change().fillna(0)

    metrics = compute_metrics(port_returns, spy_returns)
    bench_metrics = compute_metrics(spy_returns)

    print_metrics(metrics, "Factor Portfolio")
    print_metrics(bench_metrics, "Benchmark (SPY)")

    # 5. Holdings snapshot
    print_top_holdings(result["holdings"], result["scores"], n_dates=2)

    # 6. Chart
    spy_nav = (1 + spy_returns).cumprod()
    chart_path = plot_results(nav, spy_nav, output_dir=args.output_dir)

    print("\n[done] Alpha Seeker complete.")
    return chart_path


if __name__ == "__main__":
    main()
