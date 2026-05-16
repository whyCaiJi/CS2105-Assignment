"""
Backtesting engine: rebalance-based long-only portfolio simulation.
"""
import pandas as pd
import numpy as np
from factors import composite_score


def get_rebalance_dates(index: pd.DatetimeIndex, freq: str = "ME") -> pd.DatetimeIndex:
    """Return month-end or quarter-end dates that fall within the given index."""
    dummy = pd.Series(0, index=index)
    return dummy.resample(freq).last().index.intersection(index)


def run_backtest(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    start: str,
    end: str,
    top_n: int = 20,
    rebalance_freq: str = "ME",
    factor_weights: dict | None = None,
    lookback_days: int = 504,
    cost_bps: float = 10.0,
) -> dict:
    """
    Simulate a monthly-rebalanced long-only factor portfolio.

    `prices` must include a lookback period before `start` so that factors
    like momentum have enough history at the very first rebalance.

    Returns a dict with:
        nav                – cumulative NAV Series (eval period only)
        portfolio_returns  – daily returns Series (eval period only)
        holdings           – dict of {date: [tickers]}
        scores             – dict of {date: pd.Series}
    """
    prices = prices.sort_index()
    eval_prices = prices.loc[start:end]
    if eval_prices.empty:
        raise ValueError(f"No price data between {start} and {end}.")

    daily_returns = prices.pct_change().fillna(0)
    rebal_dates = get_rebalance_dates(eval_prices.index, rebalance_freq)

    port_ret_arr = pd.Series(0.0, index=eval_prices.index)
    holdings: dict = {}
    scores: dict = {}
    current_holdings: list = []

    for i, date in enumerate(rebal_dates):
        # Use full price history up to rebalance date (including pre-start lookback)
        date_loc = prices.index.get_loc(date)
        hist_start_loc = max(0, date_loc - lookback_days)
        price_window = prices.iloc[hist_start_loc : date_loc + 1]

        score = composite_score(price_window, fundamentals, factor_weights)
        score = score.dropna()
        new_holdings = score.head(top_n).index.tolist()

        # Transaction cost on turnover
        if current_holdings:
            added   = set(new_holdings) - set(current_holdings)
            removed = set(current_holdings) - set(new_holdings)
            turnover = (len(added) + len(removed)) / (2 * max(top_n, 1))
            cost = turnover * cost_bps / 10_000
        else:
            cost = cost_bps / 10_000

        holdings[date] = new_holdings
        scores[date] = score
        current_holdings = new_holdings

        # Equal-weight portfolio return for each day in the holding period
        next_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else eval_prices.index[-1]
        period_idx = eval_prices.index[(eval_prices.index > date) & (eval_prices.index <= next_date)]

        valid = [t for t in current_holdings if t in daily_returns.columns]
        if valid and len(period_idx) > 0:
            port_ret_arr.loc[period_idx] = daily_returns.loc[period_idx, valid].mean(axis=1)

        # Transaction cost applied as one-day return drag at rebalance
        if date in port_ret_arr.index:
            port_ret_arr.loc[date] -= cost

    portfolio_nav = (1 + port_ret_arr).cumprod()

    return {
        "nav":               portfolio_nav,
        "portfolio_returns": port_ret_arr,
        "holdings":          holdings,
        "scores":            scores,
    }


def compute_metrics(returns: pd.Series, benchmark_returns: pd.Series | None = None) -> dict:
    """Compute standard performance metrics."""
    ann = 252
    n = len(returns)
    if n == 0:
        return {}

    total    = (1 + returns).prod() - 1
    ann_ret  = (1 + total) ** (ann / n) - 1
    ann_vol  = returns.std() * np.sqrt(ann)
    sharpe   = ann_ret / ann_vol if ann_vol > 0 else np.nan

    nav      = (1 + returns).cumprod()
    drawdown = nav / nav.cummax() - 1
    max_dd   = drawdown.min()

    metrics = {
        "total_return":      round(total * 100, 2),
        "annualized_return": round(ann_ret * 100, 2),
        "annualized_vol":    round(ann_vol * 100, 2),
        "sharpe_ratio":      round(sharpe, 3),
        "max_drawdown":      round(max_dd * 100, 2),
        "calmar_ratio":      round(ann_ret / abs(max_dd), 3) if max_dd != 0 else np.nan,
    }

    if benchmark_returns is not None:
        bench = benchmark_returns.reindex(returns.index).fillna(0)
        excess = returns - bench
        alpha_ann    = (excess + 1).prod() ** (ann / len(excess)) - 1
        tracking_err = excess.std() * np.sqrt(ann)
        ir           = alpha_ann / tracking_err if tracking_err > 0 else np.nan

        cov      = np.cov(returns, bench)
        beta     = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        bench_ann = (1 + bench).prod() ** (ann / len(bench)) - 1
        capm_alpha = ann_ret - beta * bench_ann

        metrics.update({
            "alpha_vs_benchmark": round(alpha_ann * 100, 2),
            "capm_alpha":         round(capm_alpha * 100, 2),
            "beta":               round(beta, 3),
            "tracking_error":     round(tracking_err * 100, 2),
            "information_ratio":  round(ir, 3),
        })

    return metrics
