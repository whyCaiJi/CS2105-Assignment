"""
Backtesting engine: rebalance-based long-only portfolio simulation.
"""
import pandas as pd
import numpy as np
from factors import composite_score


def get_rebalance_dates(prices: pd.DataFrame, freq: str = "ME") -> pd.DatetimeIndex:
    """Return month-end or quarter-end dates within the price index."""
    return prices.resample(freq).last().index.intersection(prices.index)


def run_backtest(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    start: str,
    end: str,
    top_n: int = 20,
    rebalance_freq: str = "ME",
    factor_weights: dict | None = None,
    lookback_days: int = 504,        # data window fed to factors (2 years)
    cost_bps: float = 10.0,          # one-way transaction cost in basis points
) -> dict:
    """
    Simulate a monthly-rebalanced long-only factor portfolio.

    Returns a dict with:
        portfolio_returns  – daily returns Series
        holdings           – dict of {date: [tickers]}
        scores             – dict of {date: pd.Series}
    """
    prices = prices.loc[start:end].copy()
    rebal_dates = get_rebalance_dates(prices, rebalance_freq)

    portfolio_nav = pd.Series(1.0, index=prices.index)
    holdings: dict = {}
    scores: dict = {}
    current_holdings: list = []

    daily_returns = prices.pct_change().fillna(0)

    for i, date in enumerate(rebal_dates):
        # Slice history up to rebalance date for factor computation
        hist_start = prices.index[max(0, prices.index.get_loc(date) - lookback_days)]
        price_window = prices.loc[hist_start:date]

        score = composite_score(price_window, fundamentals, factor_weights)
        score = score.dropna()
        new_holdings = score.head(top_n).index.tolist()

        # Apply transaction cost on turnover
        if current_holdings:
            added = set(new_holdings) - set(current_holdings)
            removed = set(current_holdings) - set(new_holdings)
            turnover = (len(added) + len(removed)) / (2 * top_n)
            cost = turnover * cost_bps / 10_000
        else:
            cost = cost_bps / 10_000  # initial buy

        holdings[date] = new_holdings
        scores[date] = score
        current_holdings = new_holdings

        # Calculate returns until next rebalance (or end)
        next_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else prices.index[-1]
        period_idx = prices.index[(prices.index > date) & (prices.index <= next_date)]

        for d in period_idx:
            if d in daily_returns.index and current_holdings:
                valid = [t for t in current_holdings if t in daily_returns.columns]
                if valid:
                    eq_ret = daily_returns.loc[d, valid].mean()
                    portfolio_nav[d] = portfolio_nav.get(d, portfolio_nav.iloc[
                        portfolio_nav.index.get_loc(d) - 1
                    ]) * (1 + eq_ret)

        # Deduct cost at rebalance
        loc = portfolio_nav.index.get_loc(date)
        if loc > 0:
            portfolio_nav.iloc[loc] *= (1 - cost)

    portfolio_returns = portfolio_nav.pct_change().fillna(0)

    return {
        "nav": portfolio_nav,
        "portfolio_returns": portfolio_returns,
        "holdings": holdings,
        "scores": scores,
    }


def compute_metrics(returns: pd.Series, benchmark_returns: pd.Series | None = None) -> dict:
    """Compute standard performance metrics."""
    ann = 252
    total = (1 + returns).prod() - 1
    ann_ret = (1 + total) ** (ann / len(returns)) - 1
    ann_vol = returns.std() * np.sqrt(ann)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

    nav = (1 + returns).cumprod()
    drawdown = nav / nav.cummax() - 1
    max_dd = drawdown.min()

    metrics = {
        "total_return":       round(total * 100, 2),
        "annualized_return":  round(ann_ret * 100, 2),
        "annualized_vol":     round(ann_vol * 100, 2),
        "sharpe_ratio":       round(sharpe, 3),
        "max_drawdown":       round(max_dd * 100, 2),
        "calmar_ratio":       round(ann_ret / abs(max_dd), 3) if max_dd != 0 else np.nan,
    }

    if benchmark_returns is not None:
        bench_aligned = benchmark_returns.reindex(returns.index).fillna(0)
        excess = returns - bench_aligned
        alpha_ann = (excess + 1).prod() ** (ann / len(excess)) - 1
        tracking_err = excess.std() * np.sqrt(ann)
        ir = alpha_ann / tracking_err if tracking_err > 0 else np.nan

        # CAPM beta & alpha
        cov = np.cov(returns, bench_aligned)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        bench_ann = (1 + bench_aligned).prod() ** (ann / len(bench_aligned)) - 1
        capm_alpha = ann_ret - beta * bench_ann

        metrics.update({
            "alpha_vs_benchmark": round(alpha_ann * 100, 2),
            "capm_alpha":         round(capm_alpha * 100, 2),
            "beta":               round(beta, 3),
            "tracking_error":     round(tracking_err * 100, 2),
            "information_ratio":  round(ir, 3),
        })

    return metrics
