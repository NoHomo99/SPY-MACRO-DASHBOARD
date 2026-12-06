"""
SPY Pullback Entry Dashboard (v2)
Logic: pullback + fear/oversold washout -> wait for a turn (VIX rolling over, price recovering).
Requirements: streamlit yfinance pandas numpy requests
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="SPY Pullback Entries", layout="wide")
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
START = "1999-01-01"

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
st.sidebar.subheader("Pullback / washout")
lookback = st.sidebar.number_input("Measure drawdown from N-day high", value=60, step=5)
dd_thr = st.sidebar.number_input("Pullback depth (%)", value=3.5, step=0.5)
fear_mult = st.sidebar.number_input("Fear: VIX >= x times its 50d avg", value=1.25, step=0.05)
rsi_thr = st.sidebar.number_input("Oversold: RSI(14) below", value=35, step=1)
min_cond = st.sidebar.selectbox("Washout needs this many of 3 conditions", [1, 2, 3], index=1)
window = st.sidebar.number_input("Washout stays active for N days", value=7, step=1)
st.sidebar.subheader("Turn confirmation")
turn_pct = st.sidebar.number_input("VIX down from 10d high by (%)", value=15.0, step=1.0)
st.sidebar.subheader("Gates (block entries when off)")
trend_gate = st.sidebar.checkbox("SPY above 200d SMA", value=False)
credit_gate = st.sidebar.checkbox("Credit not stressed (HYG/IEF z > -1.5)", value=True)
fed_gate = st.sidebar.checkbox("Fed not hiking", value=False)
fed_months = st.sidebar.number_input("Hiking = fed funds up over last N months", value=6, min_value=1, step=1)
fed_rise = st.sidebar.number_input("...by at least (pct pts)", value=0.25, step=0.25)
cooldown = st.sidebar.number_input("Min trading days between signals", value=10, step=1)
start_year = st.sidebar.number_input("Analysis start year", value=2000, min_value=2000, max_value=2024, step=1)
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()

st.title("SPY Pullback Entries")


# ---------------- Data ----------------
def get_key() -> str:
    k = os.getenv("FRED_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("FRED_API_KEY", "")
        except Exception:
            k = ""
    return k


@st.cache_data(ttl=3600)
def fred(series: str, api_key: str, start: str) -> pd.Series:
    r = requests.get(
        FRED_URL,
        params=dict(series_id=series, api_key=api_key, file_type="json", observation_start=start),
        timeout=20,
    )
    r.raise_for_status()
    obs = pd.DataFrame(r.json()["observations"])
    v = pd.to_numeric(obs["value"], errors="coerce")
    v.index = pd.to_datetime(obs["date"])
    return v.dropna()


@st.cache_data(ttl=900)
def prices(tickers: tuple, start: str) -> pd.DataFrame:
    df = yf.download(list(tickers), start=start, auto_adjust=True, progress=False)["Close"]
    return df.dropna(how="all")


try:
    px = prices(("SPY", "^VIX", "HYG", "IEF"), START)
except Exception as e:
    st.error(f"Data load failed: {e}")
    st.stop()

spy = px["SPY"].dropna()
idx = spy.index
vix = px["^VIX"].reindex(idx).ffill()
hy = (px["HYG"] / px["IEF"]).reindex(idx).ffill()  # falling ratio = credit spreads widening

ff_chg = pd.Series(np.nan, index=idx)
if fed_gate:
    fkey = get_key()
    if not fkey:
        st.error("The Fed gate needs a FRED API key. Add FRED_API_KEY to your app secrets.")
        st.stop()
    try:
        ff_raw = fred("DFF", fkey, START)  # effective federal funds rate, daily
    except Exception as e:
        st.error(f"Fed funds data failed to load: {e}")
        st.stop()
    ff = ff_raw.reindex(ff_raw.index.union(idx)).ffill().reindex(idx).shift(1)  # 1-day lag
    ff_chg = ff - ff.shift(int(fed_months * 21))

# ---------------- Indicators ----------------
d = pd.DataFrame({"spy": spy, "vix": vix, "hy": hy, "ff_chg": ff_chg})
d["hiking"] = d.ff_chg >= fed_rise
d["high"] = d.spy.rolling(int(lookback)).max()
d["dd"] = d.spy / d.high - 1
delta = d.spy.diff()
gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
d["rsi"] = 100 - 100 / (1 + gain / loss)
d["vix50"] = d.vix.rolling(50).mean()
d["vix10hi"] = d.vix.rolling(10).max()
d["vix_off"] = d.vix / d.vix10hi - 1
d["sma5"] = d.spy.rolling(5).mean()
d["sma200"] = d.spy.rolling(200).mean()
d["hy_z"] = (d.hy - d.hy.rolling(252).mean()) / d.hy.rolling(252).std()

c_depth = d.dd <= -dd_thr / 100
c_fear = d.vix >= fear_mult * d.vix50
c_over = d.rsi < rsi_thr
n_met = c_depth.astype(int) + c_fear.astype(int) + c_over.astype(int)
washout_day = c_depth & (n_met >= min_cond)
setup = washout_day.astype(float).rolling(int(window)).max() == 1

turn = (d.vix_off <= -turn_pct / 100) & (d.spy > d.sma5)
gate = pd.Series(True, index=d.index)
if trend_gate:
    gate &= d.spy > d.sma200
if credit_gate:
    gate &= d.hy_z > -1.5
if fed_gate:
    gate &= ~d.hiking

entry_raw = setup & turn & gate

d = d.assign(c_depth=c_depth, c_fear=c_fear, c_over=c_over, setup=setup, turn=turn,
             gate=gate, entry_raw=entry_raw).iloc[260:].copy()

# Restrict analysis period. The credit gate needs HYG (launched 2007) plus a 1-year warmup,
# so when it is on, days without credit data are excluded rather than silently blocked.
d = d[d.index >= f"{int(start_year)}-01-01"]
if credit_gate:
    d = d[d.hy_z.notna()]
if len(d) < 300:
    st.error("Not enough data for these settings.")
    st.stop()
st.caption(f"Analysis period: {d.index[0].date()} to {d.index[-1].date()}"
           + (" (credit gate on: starts when HYG data allows)" if credit_gate else ""))

# De-duplicate signals with a cooldown
pos = pd.Series(range(len(d)), index=d.index)
chosen, last = [], None
for dt_ in d.index[d.entry_raw]:
    if last is None or pos[dt_] - pos[last] >= cooldown:
        chosen.append(dt_)
        last = dt_
entry_mask = pd.Series(False, index=d.index)
entry_mask.loc[chosen] = True

# ---------------- Today's status ----------------
t = d.iloc[-1]
if t.entry_raw:
    status = "🟢 ENTRY SIGNAL"
elif t.setup and not t.gate:
    status = "🟠 Washout seen, but blocked by a gate"
elif t.setup:
    status = "🟡 Washout: waiting for turn confirmation"
elif t.dd <= -dd_thr / 200:
    status = "🔵 Pullback forming"
else:
    status = "⚪ No setup (near highs)"

c1, c2, c3 = st.columns(3)
c1.metric("Status", status)
c2.metric("Drawdown from high", f"{t.dd * 100:.1f}%")
c3.metric("As of", str(d.index[-1].date()))

st.subheader("Checklist (today)")
ok = lambda b: "✅" if bool(b) else "❌"
check = pd.DataFrame(
    [
        (f"Pullback ≥ {dd_thr:g}% from {int(lookback)}d high", f"{t.dd * 100:.1f}%", ok(t.c_depth)),
        (f"Fear: VIX ≥ {fear_mult:g}x 50d avg", f"{t.vix:.1f} vs {t.vix50 * fear_mult:.1f}", ok(t.c_fear)),
        (f"Oversold: RSI(14) < {rsi_thr}", f"{t.rsi:.0f}", ok(t.c_over)),
        (f"Washout active (≥{min_cond} of 3, last {int(window)}d)", "", ok(t.setup)),
        (f"VIX down ≥ {turn_pct:g}% from 10d high", f"{t.vix_off * 100:.1f}%", ok(t.vix_off <= -turn_pct / 100)),
        ("SPY above 5d average", f"{t.spy:.2f} vs {t.sma5:.2f}", ok(t.spy > t.sma5)),
        ("Gate: SPY above 200d SMA" + ("" if trend_gate else " (off)"), f"{t.spy:.2f} vs {t.sma200:.2f}",
         ok(t.spy > t.sma200) if trend_gate else "➖"),
        ("Gate: credit not stressed" + ("" if credit_gate else " (off)"), f"z = {t.hy_z:.2f}",
         ok(t.hy_z > -1.5) if credit_gate else "➖"),
        ("Gate: Fed not hiking" + ("" if fed_gate else " (off)"),
         f"{t.ff_chg:+.2f} pts over {int(fed_months)}m" if fed_gate else "",
         ok(not t.hiking) if fed_gate else "➖"),
    ],
    columns=["Condition", "Value", "Met"],
)
st.dataframe(check, hide_index=True, use_container_width=True)

# ---------------- Chart with entry markers ----------------
st.subheader("SPY with past entry signals")
line = alt.Chart(pd.DataFrame({"Date": d.index, "SPY": d.spy.values})).mark_line().encode(
    x="Date:T", y=alt.Y("SPY:Q", scale=alt.Scale(zero=False)))
if chosen:
    pts = alt.Chart(pd.DataFrame({"Date": chosen, "SPY": d.spy.loc[chosen].values})).mark_point(
        color="red", filled=True, size=70).encode(x="Date:T", y="SPY:Q")
    st.altair_chart(line + pts, use_container_width=True)
else:
    st.altair_chart(line, use_container_width=True)
    st.warning("No entry signals with these settings. Loosen thresholds or turn off a gate.")

# ---------------- Event study ----------------
st.subheader("What happened after signals")
H = [5, 21, 63]
entry_px = d.spy.shift(-1)  # assume you buy the next day's close
fwd = {h: d.spy.shift(-1 - h) / entry_px - 1 for h in H}
mae = pd.concat([d.spy.shift(-k) for k in range(2, 23)], axis=1).min(axis=1) / entry_px - 1
mae = mae.where(fwd[21].notna())


def cohort(mask, name):
    m = mask.fillna(False)
    return {
        "Cohort": name,
        "N": int(m.sum()),
        "5d avg %": fwd[5][m].mean() * 100,
        "21d avg %": fwd[21][m].mean() * 100,
        "21d win %": (fwd[21][m].dropna() > 0).mean() * 100,
        "63d avg %": fwd[63][m].mean() * 100,
        "Avg worst dip 21d %": mae[m].mean() * 100,
    }


rows = [
    cohort(entry_mask, "Entry signals"),
    cohort(d.c_depth, "Any day in a pullback (depth only)"),
    cohort(pd.Series(True, index=d.index), "All days"),
]
st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, use_container_width=True)
st.caption("Returns are measured from the next day's close after the signal. "
           "'Worst dip' is the average lowest point in the following 21 trading days.")

st.subheader("By era (does it hold in bear markets?)")
eras = [("2000-02 dot-com bust", "2000-01-01", "2002-12-31"), ("2003-07 recovery", "2003-01-01", "2007-12-31"),
        ("2008-09 financial crisis", "2008-01-01", "2009-12-31"), ("2010-19 bull", "2010-01-01", "2019-12-31"),
        ("2020 onward", "2020-01-01", "2100-01-01")]
era_rows = []
for name, a, b in eras:
    inera = pd.Series((d.index >= a) & (d.index <= b), index=d.index)
    if not inera.any():
        continue
    m = entry_mask & inera
    era_rows.append({
        "Era": name,
        "Signals": int(m.sum()),
        "21d win %": (fwd[21][m].dropna() > 0).mean() * 100,
        "Signals 63d avg %": fwd[63][m].mean() * 100,
        "All-days 63d avg %": fwd[63][inera].mean() * 100,
        "Worst dip 21d %": mae[m].mean() * 100,
    })
st.dataframe(pd.DataFrame(era_rows).round(1), hide_index=True, use_container_width=True)

# ---------------- Robustness grid ----------------
st.subheader("Robustness grid (nearby settings)")


def sig_mask(dd_p, turn_p):
    cd = d.dd <= -dd_p / 100
    cf = d.vix >= fear_mult * d.vix50
    co = d.rsi < rsi_thr
    n = cd.astype(int) + cf.astype(int) + co.astype(int)
    su = (cd & (n >= min_cond)).astype(float).rolling(int(window), min_periods=1).max() == 1
    tn = (d.vix_off <= -turn_p / 100) & (d.spy > d.sma5)
    return su & tn & d.gate


def dedupe(raw):
    out = pd.Series(False, index=d.index)
    last = None
    for dt_ in d.index[raw]:
        if last is None or pos[dt_] - pos[last] >= cooldown:
            out.loc[dt_] = True
            last = dt_
    return out


depths = [max(1.0, dd_thr - 1), dd_thr, dd_thr + 1]
turns = [max(5.0, turn_pct - 5), turn_pct, turn_pct + 5]
res = {}
for a_ in depths:
    for b_ in turns:
        m_ = dedupe(sig_mask(a_, b_))
        res[(a_, b_)] = (int(m_.sum()), (fwd[21][m_].dropna() > 0).mean() * 100, fwd[63][m_].mean() * 100)


def grid_df(i):
    return pd.DataFrame(
        [[res[(a_, b_)][i] for b_ in turns] for a_ in depths],
        index=[f"depth {a_:g}%" for a_ in depths],
        columns=[f"VIX turn {b_:g}%" for b_ in turns],
    ).round(1)


tab1, tab2, tab3 = st.tabs(["Signals", "21d win %", "63d avg %"])
tab1.dataframe(grid_df(0), use_container_width=True)
tab2.dataframe(grid_df(1), use_container_width=True)
tab3.dataframe(grid_df(2), use_container_width=True)
base_win, base_ret = rows[2]["21d win %"], rows[2]["63d avg %"]
beat = sum(1 for v in res.values() if v[1] > base_win and v[2] > base_ret)
thin = sum(1 for v in res.values() if v[0] < 20)
st.write(f"{beat} of {len(res)} nearby settings beat All days on both 21d win % ({base_win:.1f}) "
         f"and 63d avg % ({base_ret:.1f}). {thin} cells have fewer than 20 signals, so read those loosely.")
st.caption("Centered on your sidebar settings. An edge that only appears in one cell is likely overfit.")

if chosen:
    st.subheader("Recent signals")
    rec = pd.DataFrame({
        "Date": [x.date() for x in chosen],
        "SPY": d.spy.loc[chosen].round(2).values,
        "Drawdown %": (d.dd.loc[chosen] * 100).round(1).values,
        "21d after %": (fwd[21].loc[chosen] * 100).round(1).values,
    }).iloc[::-1].head(12)
    st.dataframe(rec, hide_index=True, use_container_width=True)

st.caption("Research tool, not financial advice. Data: Yahoo Finance (SPY, VIX, HYG, IEF); FRED (fed funds, Fed gate only). "
           "Past signal performance does not guarantee future results; sample sizes are small.")
