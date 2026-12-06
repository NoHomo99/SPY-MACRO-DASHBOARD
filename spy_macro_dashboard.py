"""
SPY Pullback Entry Dashboard (v2)
Logic: pullback + fear/oversold washout -> wait for a turn (VIX rolling over, price recovering).
Requirements: streamlit yfinance pandas numpy requests
"""
import os
import math

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="SPY Pullback Entries", layout="wide")
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
START = "1999-01-01"
DIV_Y = 0.017  # assumed SPY dividend yield for option pricing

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
st.sidebar.subheader("Bull call spread (model)")
opt_dte = st.sidebar.number_input("Days to expiry at entry", value=45, min_value=14, step=5)
opt_long = st.sidebar.number_input("Long call strike vs spot (%)", value=0.0, step=0.5)
opt_short = st.sidebar.number_input("Short call strike vs spot (%)", value=5.0, step=0.5)
opt_exit = st.sidebar.number_input("Exit with N days left (0 = hold to expiry)", value=21, min_value=0, step=7)
iv_mult = st.sidebar.number_input("Implied vol = VIX x", value=1.0, step=0.05)
skew_pts = st.sidebar.number_input("Call skew: vol pts lost per +1% strike", value=0.4, step=0.1)
slip = st.sidebar.number_input("Slippage per side ($/share)", value=0.10, step=0.05)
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
    px = prices(("SPY", "^VIX", "HYG", "IEF", "^IRX"), START)
except Exception as e:
    st.error(f"Data load failed: {e}")
    st.stop()

spy = px["SPY"].dropna()
idx = spy.index
vix = px["^VIX"].reindex(idx).ffill()
hy = (px["HYG"] / px["IEF"]).reindex(idx).ffill()  # falling ratio = credit spreads widening

if "^IRX" in px.columns:
    rf = (px["^IRX"] / 100).reindex(idx).ffill().fillna(0.02)
else:
    rf = pd.Series(0.02, index=idx)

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
d = pd.DataFrame({"spy": spy, "vix": vix, "hy": hy, "ff_chg": ff_chg, "rf": rf})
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

# ---------------- Bull call spread (model) ----------------
st.header("Bull call spread on these signals (model-based)")
st.caption("Priced with Black-Scholes using VIX as implied volatility. Real quotes differ (skew, term "
           "structure, bid/ask), so treat this as a guide to the structure, not a P&L forecast.")


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_call(S, K, T, r, q, sig):
    if T <= 0:
        return max(S - K, 0.0)
    sig = max(sig, 0.05)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)


def sigma_at(S, K, vix_lvl):
    return vix_lvl / 100 * iv_mult - skew_pts / 100 * ((K / S - 1) * 100)


def spread_price(S, k1, k2, T, r, vix_lvl):
    return (bs_call(S, k1, T, r, DIV_Y, sigma_at(S, k1, vix_lvl))
            - bs_call(S, k2, T, r, DIV_Y, sigma_at(S, k2, vix_lvl)))


spy_a, vix_a, rf_a = d.spy.values, d.vix.values, d.rf.values
idx_pos = {dt_: i_ for i_, dt_ in enumerate(d.index)}


def simulate(dates, dte, long_pct, short_pct, exit_dte):
    cols = ["Date", "Spot", "VIX", "Debit", "Debit % width", "Exit value", "P&L", "Return on debit %",
            "P&L % of spot", "Stock % (same hold)"]
    if short_pct <= long_pct:
        return pd.DataFrame(columns=cols)
    hold = int(round((dte - exit_dte) * 252 / 365))
    out = []
    for dt_ in dates:
        i = idx_pos[dt_] + 1  # buy at the next day's close
        j = i + hold
        if j >= len(d):
            continue  # still open, no outcome yet
        S0, v0, r0 = spy_a[i], vix_a[i], rf_a[i]
        k1, k2 = S0 * (1 + long_pct / 100), S0 * (1 + short_pct / 100)
        debit = spread_price(S0, k1, k2, dte / 365, r0, v0) + slip
        S1, v1, r1 = spy_a[j], vix_a[j], rf_a[j]
        if exit_dte <= 0:
            val = max(S1 - k1, 0.0) - max(S1 - k2, 0.0)
        else:
            val = max(spread_price(S1, k1, k2, exit_dte / 365, r1, v1) - slip, 0.0)
        pnl = val - debit
        out.append([dt_, S0, v0, debit, debit / (k2 - k1) * 100, val, pnl, pnl / debit * 100,
                    pnl / S0 * 100, (S1 / S0 - 1) * 100])
    return pd.DataFrame(out, columns=cols)


# Today's illustrative structure
S_now, v_now, r_now = float(t.spy), float(t.vix), float(t.rf)
K1, K2 = round(S_now * (1 + opt_long / 100)), round(S_now * (1 + opt_short / 100))
if K2 > K1:
    deb = spread_price(S_now, K1, K2, opt_dte / 365, r_now, v_now) + slip
    wid = K2 - K1
    st.subheader("Today's structure (model estimate)")
    st.dataframe(pd.DataFrame({
        "Item": ["Buy call", "Sell call", "Approx. expiry", "Est. debit", "Debit % of width",
                 "Max loss", "Max profit", "Breakeven", "Reward / risk"],
        "Value": [f"{K1:g} strike", f"{K2:g} strike", str((d.index[-1] + pd.Timedelta(days=int(opt_dte))).date()),
                  f"${deb:.2f}", f"{deb / wid * 100:.0f}%", f"${deb:.2f} (x100 per spread)",
                  f"${wid - deb:.2f}", f"{K1 + deb:.2f}", f"{(wid - deb) / deb:.2f} : 1"],
    }), hide_index=True, use_container_width=True)
    st.caption(f"Based on SPY {S_now:.2f} and VIX {v_now:.1f}. Check real quotes in your broker before trading.")

trades = simulate(chosen, opt_dte, opt_long, opt_short, opt_exit)
if trades.empty:
    st.info("No completed spread trades with these settings (short strike must be above the long strike).")
else:
    gains = trades.loc[trades["P&L"] > 0, "P&L"].sum()
    losses = -trades.loc[trades["P&L"] < 0, "P&L"].sum()
    summ = pd.DataFrame({
        "Metric": ["Completed trades", "Win %", "Avg return on debit %", "Median return on debit %",
                   "Trades losing > 50% of debit (%)", "Profit factor", "Avg debit % of width",
                   "Avg spread P&L, % of spot", "Avg SPY return, same hold %"],
        "Value": [len(trades), (trades["P&L"] > 0).mean() * 100, trades["Return on debit %"].mean(),
                  trades["Return on debit %"].median(), (trades["Return on debit %"] < -50).mean() * 100,
                  gains / losses if losses > 0 else float("nan"), trades["Debit % width"].mean(),
                  trades["P&L % of spot"].mean(), trades["Stock % (same hold)"].mean()],
    })
    summ["Value"] = summ["Value"].round(1)
    st.subheader("Results on past entry signals")
    st.dataframe(summ, hide_index=True, use_container_width=True)
    st.caption("Entered at the next day's close after each signal. Signals still open are excluded. "
               "Return on debit is per dollar risked; the P&L % of spot figure puts the spread on the same "
               "footing as owning SPY.")

    era_rows2 = []
    for name, a, b in eras:
        m = (trades["Date"] >= a) & (trades["Date"] <= b)
        if m.any():
            sub = trades[m]
            era_rows2.append({"Era": name, "Trades": len(sub), "Win %": (sub["P&L"] > 0).mean() * 100,
                              "Avg return on debit %": sub["Return on debit %"].mean(),
                              "SPY same hold %": sub["Stock % (same hold)"].mean()})
    if era_rows2:
        st.subheader("Spread results by era")
        st.dataframe(pd.DataFrame(era_rows2).round(1), hide_index=True, use_container_width=True)

    st.subheader("Structure grid (days to expiry x short strike)")
    dtes, shorts = [30, 45, 60, 90], [3.0, 5.0, 7.0]
    g_res = {}
    for de in dtes:
        for sh in shorts:
            ex = 0 if opt_exit <= 0 else min(int(opt_exit), de // 2)
            tr = simulate(chosen, de, opt_long, sh, ex)
            g_res[(de, sh)] = ((tr["P&L"] > 0).mean() * 100 if len(tr) else np.nan,
                               tr["Return on debit %"].mean() if len(tr) else np.nan)

    def g_df(i):
        return pd.DataFrame([[g_res[(de, sh)][i] for sh in shorts] for de in dtes],
                            index=[f"{de} DTE" for de in dtes],
                            columns=[f"short +{sh:g}%" for sh in shorts]).round(1)

    gt1, gt2 = st.tabs(["Avg return on debit %", "Win %"])
    gt1.dataframe(g_df(1), use_container_width=True)
    gt2.dataframe(g_df(0), use_container_width=True)
    st.caption("Uses your long-strike, exit and pricing settings from the sidebar. Look for broad regions that "
               "work, not a single best cell.")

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
