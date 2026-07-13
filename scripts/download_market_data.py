"""
Download historical OHLCV data for the NIFTY 50 using one batch request.

Output:
    data/processed/market_data.csv

Schema:
    date
    symbol
    open
    high
    low
    close
    volume
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

# ==========================================================
# Configuration
# ==========================================================

START_DATE = "2020-01-01"
END_DATE = None

NIFTY50 = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS", "BHARTIARTL.NS", "CIPLA.NS", "COALINDIA.NS",
    "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS",
    "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS",
    "KOTAKBANK.NS", "LT.NS", "M&M.NS", "MARUTI.NS",
    "NESTLEIND.NS", "NTPC.NS", "ONGC.NS", "POWERGRID.NS",
    "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "TCS.NS", "TECHM.NS",
    "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS",
]

# ==========================================================
# Output location
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "market_data.csv"

# ==========================================================
# Download
# ==========================================================

print("Downloading NIFTY 50 data...\n")

raw = yf.download(
    tickers=NIFTY50,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False,
    group_by="ticker",
    progress=True,
    threads=True,
)

if raw.empty:
    raise RuntimeError("Download failed.")

# ==========================================================
# Convert MultiIndex dataframe
# ==========================================================

frames = []

for ticker in NIFTY50:

    if ticker not in raw.columns.levels[0]:
        continue

    df = raw[ticker].copy()

    if df.empty:
        continue

    df = df.reset_index()

    df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        },
        inplace=True,
    )

    df = df[
        [
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    ]

    df["symbol"] = ticker.replace(".NS", "")

    frames.append(df)

# ==========================================================
# Merge everything
# ==========================================================

market_data = pd.concat(
    frames,
    ignore_index=True,
)

market_data = market_data[
    [
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
]

market_data.sort_values(
    [
        "date",
        "symbol",
    ],
    inplace=True,
)

market_data.drop_duplicates(inplace=True)

market_data.dropna(inplace=True)

market_data.reset_index(
    drop=True,
    inplace=True,
)

market_data.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\n===================================")
print("Download Complete")
print("===================================")

print(f"Rows      : {len(market_data):,}")
print(f"Symbols   : {market_data.symbol.nunique()}")
print(f"Date From : {market_data.date.min()}")
print(f"Date To   : {market_data.date.max()}")

print(f"\nSaved to:\n{OUTPUT_FILE}")
