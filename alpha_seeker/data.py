"""
Data layer: fetch price and fundamental data from yfinance.
"""
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from io import StringIO


def get_sp500_tickers(top_n: int = 100) -> list[str]:
    """Scrape S&P 500 tickers from Wikipedia, return top_n by first appearance."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(url)
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        return tickers[:top_n]
    except Exception as e:
        print(f"[data] Wikipedia fetch failed: {e}. Using fallback list.")
        return [
            "AAPL","MSFT","GOOGL","AMZN","NVDA","META","BRK-B","JPM","V","UNH",
            "XOM","JNJ","WMT","MA","PG","LLY","CVX","MRK","ABBV","PEP",
            "KO","AVGO","COST","TMO","MCD","CSCO","ACN","DHR","ABT","WFC",
            "BAC","LIN","CRM","TXN","NEE","HON","PM","AMGN","RTX","IBM",
            "AMD","QCOM","LOW","CAT","SPGI","GE","INTU","DE","AXP","BKNG",
            "GILD","SYK","VRTX","ADI","PLD","REGN","MMC","MDLZ","SO","DUK",
            "ZTS","CI","BDX","ELV","HUM","EOG","CL","APD","ITW","GD",
            "PSA","AON","MO","FISV","TJX","CME","F","GM","USB","FDX",
            "AMAT","LRCX","KLAC","MCHP","SNPS","CDNS","NXPI","TEL","MPWR","ON",
        ]


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted close prices for tickers.
    Returns DataFrame with tickers as columns, dates as index.
    """
    print(f"[data] Downloading prices for {len(tickers)} tickers ({start} → {end})...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]] if "Close" in raw.columns else raw
    prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.5))
    print(f"[data] Got prices for {prices.shape[1]} tickers, {prices.shape[0]} trading days.")
    return prices


def download_fundamentals(tickers: list[str]) -> pd.DataFrame:
    """
    Pull key fundamental fields from yfinance .info for each ticker.
    Returns DataFrame indexed by ticker.
    """
    fields = [
        "priceToBook",       # P/B  (value)
        "trailingPE",        # P/E  (value)
        "returnOnEquity",    # ROE  (quality)
        "grossMargins",      # Gross margin (quality)
        "debtToEquity",      # D/E  (quality)
        "beta",              # Beta (low-vol proxy)
        "marketCap",
        "sector",
    ]
    records = []
    for i, t in enumerate(tickers):
        try:
            info = yf.Ticker(t).info
            row = {"ticker": t}
            for f in fields:
                row[f] = info.get(f, np.nan)
            records.append(row)
        except Exception:
            records.append({"ticker": t})
        if (i + 1) % 20 == 0:
            print(f"[data]   fundamentals {i+1}/{len(tickers)}")
    df = pd.DataFrame(records).set_index("ticker")
    print(f"[data] Fundamentals fetched for {len(df)} tickers.")
    return df
