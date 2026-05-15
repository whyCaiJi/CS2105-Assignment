"""
Reporting: plot NAV curves, drawdown, factor exposures, and print metrics table.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from tabulate import tabulate
import os


def print_metrics(metrics: dict, title: str = "Portfolio Performance"):
    rows = [(k.replace("_", " ").title(), v) for k, v in metrics.items()]
    print(f"\n{'='*50}")
    print(f"  {title}")
    print('='*50)
    print(tabulate(rows, headers=["Metric", "Value"], tablefmt="rounded_outline",
                   floatfmt=".2f"))


def plot_results(
    portfolio_nav: pd.Series,
    benchmark_nav: pd.Series,
    output_dir: str = ".",
    filename: str = "alpha_seeker_report.png",
):
    """Generate a 3-panel chart: NAV, drawdown, rolling Sharpe."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.5, 1.5]})
    fig.suptitle("Alpha Seeker — Factor Portfolio vs S&P 500", fontsize=14, fontweight="bold")

    # ── Panel 1: NAV ─────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(portfolio_nav.index, portfolio_nav.values, label="Factor Portfolio",
            color="#1f77b4", linewidth=1.8)
    bench_aligned = benchmark_nav.reindex(portfolio_nav.index).ffill()
    bench_rebased = bench_aligned / bench_aligned.iloc[0]
    ax.plot(bench_rebased.index, bench_rebased.values, label="S&P 500 (SPY)",
            color="#ff7f0e", linewidth=1.4, linestyle="--", alpha=0.85)
    ax.set_ylabel("NAV (rebased to 1.0)")
    ax.legend(loc="upper left")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mtick.ScalarFormatter())
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Drawdown ────────────────────────────────────────────────────
    ax2 = axes[1]
    dd = portfolio_nav / portfolio_nav.cummax() - 1
    dd_bench = bench_rebased / bench_rebased.cummax() - 1
    ax2.fill_between(dd.index, dd.values * 100, 0, color="#1f77b4", alpha=0.4, label="Portfolio DD")
    ax2.plot(dd_bench.index, dd_bench.values * 100, color="#ff7f0e",
             linewidth=0.9, linestyle="--", alpha=0.7, label="Benchmark DD")
    ax2.set_ylabel("Drawdown (%)")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: Rolling 12-month Sharpe ────────────────────────────────────
    ax3 = axes[2]
    port_ret = portfolio_nav.pct_change().fillna(0)
    rolling_sharpe = (
        port_ret.rolling(252).mean() / port_ret.rolling(252).std() * np.sqrt(252)
    )
    ax3.plot(rolling_sharpe.index, rolling_sharpe.values, color="#2ca02c", linewidth=1.2)
    ax3.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax3.axhline(1, color="gray", linewidth=0.6, linestyle=":")
    ax3.set_ylabel("Rolling Sharpe (1Y)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[report] Chart saved → {out_path}")
    return out_path


def print_top_holdings(holdings: dict, scores: dict, n_dates: int = 3):
    """Print the most recent rebalance holdings with their factor scores."""
    dates = sorted(holdings.keys())[-n_dates:]
    for d in dates:
        tickers = holdings[d]
        score = scores[d].reindex(tickers)
        df = pd.DataFrame({"Score": score.round(3)})
        print(f"\n--- Holdings at {d.date()} (top {len(tickers)}) ---")
        print(tabulate(df.reset_index(), headers=["Ticker", "Composite Score"],
                       tablefmt="simple", floatfmt=".3f"))
