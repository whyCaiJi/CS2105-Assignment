"""
Factor construction: compute and normalize cross-sectional alpha factors.
"""
import pandas as pd
import numpy as np
from scipy.stats import zscore


# ── helpers ──────────────────────────────────────────────────────────────────

def _winsorize(s: pd.Series, pct: float = 0.01) -> pd.Series:
    lo, hi = s.quantile(pct), s.quantile(1 - pct)
    return s.clip(lo, hi)


def _cs_zscore(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score with winsorization."""
    s = _winsorize(s)
    std = s.std()
    if std == 0 or np.isnan(std):
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / std


# ── price-based factors ───────────────────────────────────────────────────────

def momentum_factor(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.Series:
    """
    12-1 month price momentum.
    lookback: ~252 trading days (12 months); skip: ~21 days (1 month lag).
    Higher score = stronger recent momentum.
    """
    if len(prices) < lookback + skip:
        return pd.Series(np.nan, index=prices.columns)
    ret = prices.iloc[-skip] / prices.iloc[-(lookback + skip)] - 1
    return _cs_zscore(ret)


def low_volatility_factor(prices: pd.DataFrame, window: int = 252) -> pd.Series:
    """
    Annualized realized volatility, negated so lower-vol stocks score higher.
    """
    if len(prices) < window:
        return pd.Series(np.nan, index=prices.columns)
    rets = prices.pct_change().dropna()
    vol = rets.tail(window).std() * np.sqrt(252)
    return _cs_zscore(-vol)  # negate: low vol → high score


def reversal_factor(prices: pd.DataFrame, window: int = 21) -> pd.Series:
    """
    Short-term reversal: past 1-month losers expected to revert.
    """
    if len(prices) < window:
        return pd.Series(np.nan, index=prices.columns)
    ret = prices.iloc[-1] / prices.iloc[-window] - 1
    return _cs_zscore(-ret)  # negate: recent losers get high score


# ── fundamental factors ───────────────────────────────────────────────────────

def value_factor(fundamentals: pd.DataFrame) -> pd.Series:
    """
    Composite value: low P/B + low P/E → high score.
    We negate P/B and P/E so cheaper stocks rank higher.
    """
    scores = pd.DataFrame(index=fundamentals.index)
    if "priceToBook" in fundamentals:
        scores["pb"] = _cs_zscore(-fundamentals["priceToBook"].replace(0, np.nan))
    if "trailingPE" in fundamentals:
        scores["pe"] = _cs_zscore(-fundamentals["trailingPE"].replace(0, np.nan))
    if scores.empty:
        return pd.Series(np.nan, index=fundamentals.index)
    return scores.mean(axis=1, skipna=True)


def quality_factor(fundamentals: pd.DataFrame) -> pd.Series:
    """
    Composite quality: high ROE, high gross margin, low D/E → high score.
    """
    scores = pd.DataFrame(index=fundamentals.index)
    if "returnOnEquity" in fundamentals:
        scores["roe"] = _cs_zscore(fundamentals["returnOnEquity"])
    if "grossMargins" in fundamentals:
        scores["gm"] = _cs_zscore(fundamentals["grossMargins"])
    if "debtToEquity" in fundamentals:
        scores["de"] = _cs_zscore(-fundamentals["debtToEquity"].replace(0, np.nan))
    if scores.empty:
        return pd.Series(np.nan, index=fundamentals.index)
    return scores.mean(axis=1, skipna=True)


# ── composite score ───────────────────────────────────────────────────────────

def composite_score(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    weights: dict | None = None,
) -> pd.Series:
    """
    Combine all factors into a single alpha score.
    Default weights: momentum 30%, low-vol 20%, value 25%, quality 25%.
    """
    if weights is None:
        weights = {"momentum": 0.30, "low_vol": 0.20, "value": 0.25, "quality": 0.25}

    tickers = prices.columns.intersection(fundamentals.index)
    fund = fundamentals.loc[tickers]

    factor_map = {
        "momentum":  momentum_factor(prices[tickers]),
        "low_vol":   low_volatility_factor(prices[tickers]),
        "value":     value_factor(fund),
        "quality":   quality_factor(fund),
    }

    score = pd.Series(0.0, index=tickers)
    total_w = 0.0
    for name, w in weights.items():
        f = factor_map.get(name, pd.Series(np.nan, index=tickers))
        valid = f.reindex(tickers).dropna()
        if len(valid) < 5:
            continue
        score = score.add(f.reindex(tickers).fillna(0) * w, fill_value=0)
        total_w += w

    if total_w > 0:
        score /= total_w

    return score.sort_values(ascending=False)
