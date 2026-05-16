"""
Alpha Seeker — entry point.

Usage:
    python main.py [--start 2019-01-01] [--end 2024-12-31] [--top_n 20]
                   [--universe 80] [--freq ME] [--cost_bps 10]
                   [--mode auto|live|synthetic]

Modes:
    auto       Try yfinance; fall back to synthetic data if network blocked.
    live       Force yfinance (fails loudly if network unavailable).
    synthetic  Always use built-in synthetic data (fast, offline).
"""
import argparse
import sys
import os
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np

from backtest import run_backtest, compute_metrics
from report import print_metrics, plot_results, print_top_holdings


# ── data loading helpers ──────────────────────────────────────────────────────

def _try_live(tickers, data_start, end):
    """Attempt yfinance download; return (prices, fundamentals, spy) or raise."""
    from data import download_prices, download_fundamentals
    import yfinance as yf

    prices = download_prices(tickers, str(data_start.date()), end)
    if prices.empty or prices.shape[1] < 10:
        raise RuntimeError("Too few tickers downloaded (likely network blocked).")

    fundamentals = download_fundamentals(prices.columns.tolist())

    spy_raw = yf.download("SPY", start=data_start, end=end,
                          auto_adjust=True, progress=False)
    if spy_raw.empty:
        raise RuntimeError("SPY download failed.")
    spy_prices = spy_raw["Close"].squeeze()
    return prices, fundamentals, spy_prices


def _use_synthetic(tickers, data_start, end):
    """Generate synthetic price + fundamental data offline."""
    from synthetic_data import generate_prices, generate_fundamentals, TICKERS as ALL

    use = [t for t in ALL if t in tickers or len(tickers) == 0][:len(tickers)]
    if not use:
        use = ALL[:len(tickers)]

    print("[data] Generating synthetic price data...")
    prices = generate_prices(use, str(data_start.date()), end)
    fundamentals = generate_fundamentals(use)

    print("[data] Generating synthetic SPY benchmark...")
    spy_prices = generate_prices(["SPY"], str(data_start.date()), end, seed=99)["SPY"]

    print(f"[data] Synthetic data: {prices.shape[1]} stocks × {prices.shape[0]} days.")
    return prices, fundamentals, spy_prices


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="US Stock Alpha Seeker")
    p.add_argument("--start",      default="2019-01-01")
    p.add_argument("--end",        default="2024-12-31")
    p.add_argument("--top_n",      type=int,   default=20)
    p.add_argument("--universe",   type=int,   default=80)
    p.add_argument("--freq",       default="ME", help="ME=monthly, QE=quarterly")
    p.add_argument("--cost_bps",   type=float, default=10.0)
    p.add_argument("--output_dir", default=".")
    p.add_argument("--mode",       default="auto",
                   choices=["auto", "live", "synthetic"])
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "="*60)
    print("  US Stock Alpha Seeker — Multi-Factor Model")
    print("="*60)
    print(f"  Period  : {args.start}  →  {args.end}")
    print(f"  Universe: {args.universe} stocks")
    print(f"  Hold    : top {args.top_n}  |  rebalance: {args.freq}")
    print(f"  Cost    : {args.cost_bps} bps one-way  |  mode: {args.mode}")
    print("="*60 + "\n")

    # ── resolve tickers ───────────────────────────────────────────────────────
    if args.mode in ("live", "auto"):
        try:
            from data import get_sp500_tickers
            tickers = get_sp500_tickers(args.universe)
        except Exception:
            from synthetic_data import TICKERS as tickers
            tickers = tickers[:args.universe]
    else:
        from synthetic_data import TICKERS as tickers
        tickers = tickers[:args.universe]

    data_start = pd.Timestamp(args.start) - pd.DateOffset(years=2)

    # ── load data ─────────────────────────────────────────────────────────────
    prices = fundamentals = spy_prices = None

    if args.mode == "live":
        prices, fundamentals, spy_prices = _try_live(tickers, data_start, args.end)

    elif args.mode == "synthetic":
        prices, fundamentals, spy_prices = _use_synthetic(tickers, data_start, args.end)

    else:  # auto
        try:
            prices, fundamentals, spy_prices = _try_live(tickers, data_start, args.end)
        except Exception as e:
            print(f"[data] Live data unavailable ({e}). Switching to synthetic mode.\n")
            prices, fundamentals, spy_prices = _use_synthetic(tickers, data_start, args.end)

    # ── backtest ──────────────────────────────────────────────────────────────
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
    port_returns = result["portfolio_returns"]

    # Align SPY
    spy_aligned = spy_prices.reindex(port_returns.index).ffill()
    spy_returns  = spy_aligned.pct_change().fillna(0)
    spy_nav      = (1 + spy_returns).cumprod()

    # ── metrics ───────────────────────────────────────────────────────────────
    metrics       = compute_metrics(port_returns, spy_returns)
    bench_metrics = compute_metrics(spy_returns)

    print_metrics(metrics,       "Factor Portfolio")
    print_metrics(bench_metrics, "Benchmark (SPY)")

    # ── holdings snapshot ─────────────────────────────────────────────────────
    print_top_holdings(result["holdings"], result["scores"], n_dates=2)

    # ── chart ─────────────────────────────────────────────────────────────────
    chart_path = plot_results(nav, spy_nav, output_dir=args.output_dir)
    print("\n[done] Alpha Seeker complete.")
    return chart_path


if __name__ == "__main__":
    main()
