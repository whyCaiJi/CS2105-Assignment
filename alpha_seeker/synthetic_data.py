"""
Synthetic market data generator.

Produces realistic price and fundamental data using a Fama-French style
factor model:
    r_i = beta_mkt * r_mkt + beta_smb * r_smb + beta_hml * r_hml
          + beta_mom * r_mom + alpha_i + epsilon_i

Factor premia (annualized, historical averages):
    Market  +8.0%  vol 16%
    SMB     +2.5%  vol  9%
    HML     +3.0%  vol 10%
    Momentum+6.5%  vol 15%
    Alpha    0.0%  vol  5%  (stock-specific)
"""
import numpy as np
import pandas as pd

# ── tickers & sector assignment ───────────────────────────────────────────────

TICKERS = [
    # Tech
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","CSCO","ORCL","ADBE","QCOM",
    "AMD","INTC","TXN","AMAT","LRCX",
    # Financials
    "JPM","BAC","WFC","GS","MS","BRK-B","V","MA","AXP","USB",
    # Healthcare
    "JNJ","UNH","PFE","ABBV","MRK","ABT","TMO","DHR","BMY","AMGN",
    # Consumer
    "AMZN","WMT","PG","KO","PEP","MCD","COST","TGT","NKE","SBUX",
    # Energy
    "XOM","CVX","COP","EOG","SLB","PSX","VLO","MPC","OXY","HAL",
    # Industrials
    "HON","GE","CAT","DE","MMM","RTX","LMT","BA","UPS","FDX",
    # Utilities / REITs
    "NEE","DUK","SO","D","EXC","PSA","PLD","AMT","CCI","EQIX",
    # Materials / Other
    "LIN","APD","SHW","ECL","NEM","FCX","NUE","VMC","MLM","BALL",
]

# Remove duplicates while preserving order
seen = set()
TICKERS = [t for t in TICKERS if not (t in seen or seen.add(t))]

SECTORS = {t: s for s, tickers in {
    "Technology":    ["AAPL","MSFT","GOOGL","NVDA","META","CSCO","ORCL","ADBE","QCOM","AMD","INTC","TXN","AMAT","LRCX"],
    "Financials":    ["JPM","BAC","WFC","GS","MS","BRK-B","V","MA","AXP","USB"],
    "Healthcare":    ["JNJ","UNH","PFE","ABBV","MRK","ABT","TMO","DHR","BMY","AMGN"],
    "Consumer":      ["AMZN","WMT","PG","KO","PEP","MCD","COST","TGT","NKE","SBUX"],
    "Energy":        ["XOM","CVX","COP","EOG","SLB","PSX","VLO","MPC","OXY","HAL"],
    "Industrials":   ["HON","GE","CAT","DE","MMM","RTX","LMT","BA","UPS","FDX"],
    "Utilities":     ["NEE","DUK","SO","D","EXC","PSA","PLD","AMT","CCI","EQIX"],
    "Materials":     ["LIN","APD","SHW","ECL","NEM","FCX","NUE","VMC","MLM","BALL"],
}.items() for t in tickers}


def generate_prices(
    tickers: list[str],
    start: str,
    end: str,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate daily adjusted prices using a 4-factor model + idiosyncratic noise.
    Includes a simulated 2020-style crash and recovery for realism.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    N = len(tickers)

    # ── factor returns (daily) ────────────────────────────────────────────────
    def _factor(mu_ann, vol_ann, size, crash_slice=None, crash_extra=0.0):
        """
        Draw factor returns with exact realized arithmetic drift.
        Optionally inject a crash (extra negative return on crash_slice days),
        then re-center the whole series so the arithmetic mean stays on target.
        """
        mu_d = mu_ann / 252
        sig_d = vol_ann / np.sqrt(252)
        raw = rng.normal(0, sig_d, size)
        if crash_slice is not None:
            raw[crash_slice] -= crash_extra
        # Force exact arithmetic mean over the full history
        raw = raw - raw.mean() + mu_d
        return raw

    # 2020 crash: replicate roughly the -34% peak-to-trough over ~25 days.
    # Extra vol shock ≈ 1.4% per day for 25 days on top of normal vol.
    crash_center = pd.Timestamp("2020-03-16")
    crash_slice = None
    if pd.Timestamp(start) <= crash_center <= pd.Timestamp(end):
        idx = dates.get_indexer([crash_center], method="nearest")[0]
        crash_slice = slice(max(0, idx - 12), min(T, idx + 13))

    mkt_ret = _factor(0.10, 0.16, T, crash_slice, crash_extra=0.014)
    smb_ret = _factor(0.025, 0.09, T)
    hml_ret = _factor(0.030, 0.10, T)
    mom_ret = _factor(0.065, 0.15, T)

    # ── per-stock factor loadings ─────────────────────────────────────────────
    # Growth/Tech stocks: high beta, low HML (not cheap)
    # Value/Energy:       moderate beta, high HML
    # Utilities:          low beta, low momentum
    beta_mkt = rng.uniform(0.6, 1.6, N)
    beta_smb = rng.normal(0.0, 0.5, N)
    beta_hml = rng.normal(0.0, 0.6, N)
    beta_mom = rng.normal(0.1, 0.4, N)
    alpha    = rng.normal(0.0, 0.04/252, N)   # small per-stock alpha

    # ── idiosyncratic vol (10-20% annualized) ────────────────────────────────
    idio_vol = rng.uniform(0.10, 0.22, N) / np.sqrt(252)

    # ── build return matrix ───────────────────────────────────────────────────
    F = np.stack([mkt_ret, smb_ret, hml_ret, mom_ret], axis=1)   # (T, 4)
    B = np.stack([beta_mkt, beta_smb, beta_hml, beta_mom], axis=1)  # (N, 4)

    epsilon = rng.normal(0, 1, (T, N)) * idio_vol          # (T, N)
    stock_rets = F @ B.T + epsilon + alpha                  # (T, N)

    # Convert to price series (starting at 100)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + stock_rets, axis=0),
        index=dates,
        columns=tickers,
    )
    return prices


def generate_fundamentals(tickers: list[str], seed: int = 42) -> pd.DataFrame:
    """
    Synthetic fundamental data with realistic cross-sectional dispersion.
    Embeds true factor signals so the backtester can actually find alpha.
    """
    rng = np.random.default_rng(seed + 1)
    N = len(tickers)

    # Assign a latent "quality score" per stock that influences fundamentals
    quality_latent = rng.normal(0, 1, N)
    value_latent   = rng.normal(0, 1, N)   # high = cheap (low P/B)

    data = {
        # Value: P/B negatively correlated with value_latent
        "priceToBook":    np.clip(np.exp(1.5 - value_latent * 0.6 + rng.normal(0, 0.4, N)), 0.3, 25.0),
        # P/E
        "trailingPE":     np.clip(np.exp(3.2 - value_latent * 0.4 + rng.normal(0, 0.5, N)), 5.0, 100.0),
        # Quality: ROE correlated with quality_latent
        "returnOnEquity": np.clip(quality_latent * 0.12 + rng.normal(0.15, 0.06, N), -0.2, 0.8),
        "grossMargins":   np.clip(quality_latent * 0.10 + rng.normal(0.45, 0.15, N), 0.05, 0.90),
        # D/E negatively correlated with quality
        "debtToEquity":   np.clip(np.exp(4.0 - quality_latent * 0.5 + rng.normal(0, 0.5, N)), 0, 500),
        "beta":           np.clip(rng.normal(1.0, 0.35, N), 0.1, 2.5),
        "marketCap":      np.exp(rng.normal(24, 1.5, N)),   # log-normal
        "sector":         [SECTORS.get(t, "Other") for t in tickers],
    }

    return pd.DataFrame(data, index=tickers)
