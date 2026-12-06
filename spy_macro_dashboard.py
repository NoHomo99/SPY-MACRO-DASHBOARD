"""
SPY Macro Filter Dashboard
Setup:   pip install streamlit yfinance pandas numpy requests lxml
Key:     free FRED API key -> https://fred.stlouisfed.org/docs/api/api_key.html
Run:     export FRED_API_KEY=your_key && streamlit run spy_macro_dashboard.py
"""
import io
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="SPY Macro Filter", layout="wide")
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
START = "2012-01-01"

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
key = st.sidebar.text_input("FRED API key", value=os.getenv("FRED_API_KEY", ""), type="password")
vix_thr = st.sidebar.number_input("VIX threshold", value=25.0, step=1.0)
use_breadth = st.sidebar.checkbox("Include live breadth (slow, ~500 tickers)", value=False)
full_cut = st.sidebar.slider("Full position at score >=", 0.0, 1.0, 0.66, 0.01)
half_cut = st.sidebar.slider("Half position at score >=", 0.0, 1.0, 0.33, 0.01)
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()

st.title("SPY Macro Filter")
if not key:
    st.info("Enter your FRED API key in the sidebar to load data.")
    st.stop()


# ---------------- Data ----------------
@st.cache_data(ttl=3600)
def fred(series: str, api_key: str) -> pd.Series:
    r = requests.get(
        FRED_URL,
        params=dict(series_id=series, api_key=api_key, file_type="json", observation_start=START),
        timeout=20,
    )
    r.raise_for_status()
    d = pd.DataFrame(r.json()["observations"])
    s = pd.to_numeric(d["value"], errors="coerce")
    s.index = pd.to_datetime(d["date"])
    return s.dropna()


@st.cache_data(ttl=900)
def prices(tickers: tuple) -> pd.DataFrame:
    df = yf.download(list(tickers), start=START, auto_adjust=True, progress=False)["Close"]
    return df.dropna(how="all")


@st.cache_data(ttl=86400)
def breadth_pct() -> float:
    html = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    ).text
    tickers = pd.read_html(io.StringIO(html))[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
    px = yf.download(tickers, period="14mo", auto_adjust=True, progress=False)["Close"]
    sma = px.rolling(200).mean().iloc[-1]
    ok = sma.notna()
    return float((px.iloc[-1][ok] > sma[ok]).mean() * 100)


try:
    px = prices(("SPY", "^VIX"))
    hy = fred("BAMLH0A0HYM2", key)   # ICE BofA US High Yield OAS
    nfci = fred("NFCI", key)         # Chicago Fed National Financial Conditions
    curve = fred("T10Y3M", key)      # 10y minus 3m Treasury
except Exception as e:
    st.error(f"Data load failed: {e}")
    st.stop()

spy, vix = px["SPY"].dropna(), px["^VIX"].dropna()
idx = spy.index


def daily(s: pd.Series, lag: int) -> pd.Series:
    """Forward-fill onto SPY trading days, then lag to mimic release delays."""
    return s.reindex(s.index.union(idx)).ffill().reindex(idx).shift(lag)


hy_d, nfci_d, curve_d = daily(hy, 1), daily(nfci, 5), daily(curve, 1)
vix_d = vix.reindex(idx).ffill()

inputs = pd.DataFrame(
    {
        "SPY": spy,
        "SPY 200d SMA": spy.rolling(200).mean(),
        "HY OAS (%)": hy_d,
        "HY OAS 1y avg": hy_d.rolling(252).mean(),
        "VIX": vix_d,
        "NFCI": nfci_d,
        "NFCI 1y avg": nfci_d.rolling(252).mean(),
        "10y-3m (%)": curve_d,
    }
).iloc[260:]

signals = pd.DataFrame(
    {
        "Trend (SPY > 200d SMA)": inputs["SPY"] > inputs["SPY 200d SMA"],
        "Credit (HY OAS < 1y avg)": inputs["HY OAS (%)"] < inputs["HY OAS 1y avg"],
        f"Volatility (VIX < {vix_thr:g})": inputs["VIX"] < vix_thr,
        "Fin. conditions (NFCI < 1y avg)": inputs["NFCI"] < inputs["NFCI 1y avg"],
        "Yield curve (10y-3m > 0)": inputs["10y-3m (%)"] > 0,
    }
).astype(int)

latest = signals.iloc[-1].copy()
max_score = len(latest)
if use_breadth:
    try:
        b = breadth_pct()
        latest["Breadth (% > 200d SMA > 50)"] = int(b > 50)
        max_score += 1
    except Exception as e:
        st.warning(f"Breadth unavailable: {e}")
        b = None
else:
    b = None

score = int(latest.sum())
frac = score / max_score
exposure = 1.0 if frac >= full_cut else 0.5 if frac >= half_cut else 0.0

# ---------------- Display ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Composite score", f"{score} / {max_score}")
c2.metric("Suggested exposure", f"{exposure:.0%}")
c3.metric("As of", str(inputs.index[-1].date()))

st.subheader("Signals")
cols = st.columns(len(latest))
for col, (name, val) in zip(cols, latest.items()):
    col.metric(name, "Risk-on ✅" if val else "Risk-off ❌")

st.subheader("Latest inputs")
last = inputs.iloc[-1]
table = pd.DataFrame(
    {
        "Value": [last["SPY"], last["SPY 200d SMA"], last["HY OAS (%)"], last["HY OAS 1y avg"],
                  last["VIX"], last["NFCI"], last["NFCI 1y avg"], last["10y-3m (%)"]]
        + ([b] if b is not None else []),
    },
    index=["SPY", "SPY 200d SMA", "HY OAS (%)", "HY OAS 1y avg", "VIX", "NFCI", "NFCI 1y avg",
           "10y-3m (%)"] + (["Breadth (% above 200d)"] if b is not None else []),
).round(2)
st.dataframe(table, use_container_width=True)

st.subheader("History (5 signals, lagged for release delays)")
hist = signals.sum(axis=1)
st.line_chart(pd.DataFrame({"Score": hist, "Score (10d avg)": hist.rolling(10).mean()}))
st.line_chart(inputs["SPY"].rename("SPY"))

# Simple backtest: exposure set from prior day's score, vs buy and hold
f = hist / signals.shape[1]
expo = pd.Series(np.where(f >= full_cut, 1.0, np.where(f >= half_cut, 0.5, 0.0)), index=f.index).shift(1)
ret = spy.pct_change().reindex(f.index)
bt = pd.DataFrame({"Filter": (1 + (ret * expo).fillna(0)).cumprod(),
                   "Buy & hold": (1 + ret.fillna(0)).cumprod()})
st.subheader("Rough backtest (no costs, taxes, or T-bill yield on cash)")
st.line_chart(bt)
dd = bt / bt.cummax() - 1
st.write("Max drawdown:", dd.min().map("{:.1%}".format).to_dict())

st.caption("Research tool, not financial advice. Data: Yahoo Finance, FRED (ICE BofA, Chicago Fed, Treasury). "
           "Breadth is live-only and excluded from the historical score.")
