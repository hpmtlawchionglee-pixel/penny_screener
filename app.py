"""
Bursa Penny Screener – mobile web app (Streamlit)
Run locally:   streamlit run app.py
Deploy free:   share.streamlit.io  (see README.md)
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import bursa_penny_screener as bs

st.set_page_config(page_title="Bursa Penny Screener", page_icon="📈", layout="centered",
                   initial_sidebar_state="collapsed")

# ---------- mobile-friendly styling ----------
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 720px;}
.card {border: 1px solid rgba(128,128,128,.35); border-radius: 14px; padding: 12px 14px; margin-bottom: 10px;}
.card h4 {margin: 0 0 2px 0; font-size: 1.05rem;}
.sub {opacity: .7; font-size: .8rem; margin-bottom: 8px;}
.grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; text-align: center;}
.grid div {background: rgba(128,128,128,.10); border-radius: 8px; padding: 6px 2px;}
.grid b {display:block; font-size: 1rem;}
.grid span {font-size: .68rem; opacity: .75;}
.entry b {color: #1a9c53;} .stop b {color: #d64545;} .tgt b {color: #2f6fdb;}
.badge {float: right; background: #1a9c53; color: #fff; border-radius: 10px; padding: 2px 8px; font-size: .8rem;}
.sig {font-size: .78rem; margin-top: 8px; opacity: .85;}
.pts {font-size: .72rem; opacity: .7; margin-top: 4px;}
</style>
""", unsafe_allow_html=True)

st.markdown("### 📈 Bursa Penny Screener")
st.caption("RM0.15–0.50 · EMA · BOLL · RSI · RVI · MACD · KDJ · potential BUY only")

DEMO = st.query_params.get("demo") == "1"


# ---------- data (cached 1 hour so the phone loads fast) ----------
def _demo_data(n_stocks=120):
    rng = np.random.default_rng(int(datetime.now().strftime("%Y%m%d")))
    hist, rows = {}, []
    for i in range(n_stocks):
        n = 250
        r = rng.normal(0, 0.02, n)
        r[-15:] += rng.choice([-0.01, 0.01, 0.004])
        c = rng.uniform(0.15, 0.5) * np.exp(np.cumsum(r) - np.cumsum(r)[-1])
        o = c * (1 + rng.normal(0, 0.005, n))
        h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.01, n)))
        l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.01, n)))
        t = f"{1000 + i:04d}.KL"
        hist[t] = pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=rng.integers(1e5, 5e6, n)),
                               index=pd.bdate_range(end=datetime.now().date(), periods=n))
        rows.append(dict(name=f"DEMO{i}", description=f"Demo Company {i} Bhd", yahoo=t))
    return pd.DataFrame(rows), hist


@st.cache_data(ttl=3600, show_spinner=False)
def load_data(min_price: float, max_price: float, min_vol: float, codes: tuple[str, ...], demo: bool):
    if demo:
        return _demo_data()
    args = SimpleNamespace(min_price=min_price, max_price=max_price, min_vol=min_vol,
                           codes=None)
    if codes:
        uni = pd.DataFrame({"name": list(codes), "description": "", "yahoo": [f"{c}.KL" for c in codes]})
    else:
        uni = bs.build_universe(args)
    hist = bs.download_history(uni["yahoo"].tolist(), bs.DEFAULTS["history"])
    return uni, hist


# ---------- settings ----------
with st.expander("⚙️ Settings", expanded=False):
    c1, c2 = st.columns(2)
    min_price = c1.number_input("Min price (RM)", 0.0, 5.0, 0.15, 0.005, format="%.3f")
    max_price = c2.number_input("Max price (RM)", 0.0, 5.0, 0.50, 0.005, format="%.3f")
    min_score = st.slider("Min score (out of 12)", 4, 12, 7)
    c3, c4 = st.columns(2)
    min_vol = c3.number_input("Min volume (shares)", 0, 100_000_000, 1_000_000, 100_000)
    min_rr = c4.number_input("Min reward:risk", 0.5, 5.0, 1.5, 0.1)
    vol_label = st.radio("Volume must exceed min on", ["20-day average", "Latest day", "Both"], horizontal=True)
    vol_basis = {"20-day average": "avg", "Latest day": "last", "Both": "both"}[vol_label]
    codes_txt = st.text_area("Own stock codes (optional, comma or line separated – skips TradingView)",
                             placeholder="0166, 5099, 7106", height=70)

codes = tuple(sorted({c.strip().upper().replace(".KL", "") for c in codes_txt.replace(",", "\n").splitlines()
                      if c.strip()}))

b1, b2 = st.columns([3, 1])
run = b1.button("🔍 Scan now", type="primary", width="stretch")
if b2.button("↻ Refresh", width="stretch", help="Clear cached prices and download again"):
    load_data.clear()
    run = True

if run:
    st.session_state["scanned"] = True

if not st.session_state.get("scanned"):
    st.info("Tap **Scan now** to screen Bursa stocks. The first scan takes 1–3 minutes; "
            "results are then cached for an hour.")
    st.stop()

with st.spinner("Downloading prices and calculating indicators…"):
    try:
        uni, hist = load_data(min_price, max_price, min_vol, codes, DEMO)
    except Exception as e:
        st.error(f"Could not download data: {e}")
        st.stop()
    allres = bs.score_all(uni, hist, log=lambda *_: None)
    buy = bs.filter_buys(allres, min_price, max_price, min_score, min_vol, min_rr, vol_basis)

if DEMO:
    st.warning("DEMO mode – simulated prices, not real stocks.")

data_date = allres["Last_Date"].max() if not allres.empty else "-"
st.markdown(f"""<div class="grid" style="grid-template-columns:repeat(3,1fr);margin:6px 0 12px">
<div><b>{len(allres)}</b><span>Scanned</span></div>
<div class="entry"><b>{len(buy)}</b><span>Potential BUY</span></div>
<div><b>{data_date}</b><span>Data date</span></div></div>""", unsafe_allow_html=True)

if buy.empty:
    st.warning("No stock meets all buy conditions today. Try lowering the min score or volume in Settings.")
    st.stop()

st.download_button("⬇️ Download list (CSV)", buy.to_csv(index=False).encode(),
                   file_name=f"bursa_buy_{datetime.now():%Y%m%d}.csv", mime="text/csv",
                   width="stretch")

sort_by = st.radio("Sort by", ["Score", "Reward:Risk", "Volume"], horizontal=True)
key = {"Score": ["Score", "Reward_Risk"], "Reward:Risk": ["Reward_Risk", "Score"], "Volume": ["LastVol", "AvgVol20"]}[sort_by]
buy = buy.sort_values(key, ascending=False)

tab_list, tab_chart, tab_table = st.tabs(["📋 Buy list", "📊 Chart", "🧮 Table"])


def fmt(x):
    return f"{x:.3f}"


with tab_list:
    for _, r in buy.iterrows():
        pts = " · ".join(f"{k} {int(r[f'{k}_pts'])}/2" for k in ["EMA", "BOLL", "RSI", "RVI", "MACD", "KDJ"])
        company = r["Company"] if isinstance(r["Company"], str) and r["Company"] else ""
        st.markdown(f"""
<div class="card">
  <span class="badge">{int(r['Score'])}/12</span>
  <h4>{r['Name']} <small style="opacity:.6">{r['Code']}</small></h4>
  <div class="sub">{company} · Close RM{fmt(r['Close'])} · RSI {r['RSI']}<br>Vol today {int(r['LastVol']):,} · 20d avg {int(r['AvgVol20']):,}</div>
  <div class="grid">
    <div class="entry"><b>{fmt(r['Entry'])}</b><span>Entry</span></div>
    <div><b>{fmt(r['Entry_Max'])}</b><span>Max buy</span></div>
    <div class="stop"><b>{fmt(r['Stop_Loss'])}</b><span>Stop −{r['Risk_pct']}%</span></div>
    <div class="tgt"><b>{fmt(r['Target'])}</b><span>Target {r['Reward_Risk']}R</span></div>
  </div>
  <div class="pts">{pts}</div>
  <div class="sig">{r['Signals'] or 'Trend & momentum aligned'}</div>
</div>""", unsafe_allow_html=True)


def chart(df: pd.DataFrame, row) -> go.Figure:
    df = df.iloc[-120:].copy()
    full = hist[f"{row['Code']}.KL"]
    c = full["Close"]
    e9, e21, e50 = bs.ema(c, 9), bs.ema(c, 21), bs.ema(c, 50)
    mid, up, lo = bs.bollinger(c)
    r = bs.rsi(c)
    ml, ms, mh = bs.macd(c)
    k, d, j = bs.kdj(full)
    rv, rvs = bs.rvi(full)
    idx = df.index
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.46, 0.135, 0.135, 0.135, 0.135],
                        subplot_titles=("", "RSI 14", "MACD", "KDJ", "RVI"))
    fig.add_trace(go.Candlestick(x=idx, open=df.Open, high=df.High, low=df.Low, close=df.Close,
                                 name="Price", showlegend=False), 1, 1)
    for s, nm, col in [(e9, "EMA9", "#f39c12"), (e21, "EMA21", "#8e44ad"), (e50, "EMA50", "#34495e")]:
        fig.add_trace(go.Scatter(x=idx, y=s.loc[idx], name=nm, line=dict(width=1.2, color=col)), 1, 1)
    for s, nm in [(up, "BB up"), (mid, "BB mid"), (lo, "BB low")]:
        fig.add_trace(go.Scatter(x=idx, y=s.loc[idx], name=nm, line=dict(width=1, dash="dot", color="#7f8c8d"),
                                 showlegend=False), 1, 1)
    for y, col, nm in [(row["Entry"], "#1a9c53", "Entry"), (row["Stop_Loss"], "#d64545", "Stop"),
                       (row["Target"], "#2f6fdb", "Target")]:
        fig.add_hline(y=y, line=dict(color=col, width=1.3, dash="dash"), row=1, col=1,
                      annotation_text=f"{nm} {y:.3f}", annotation_position="top right")
    fig.add_trace(go.Scatter(x=idx, y=r.loc[idx], line=dict(color="#8e44ad", width=1.2), showlegend=False), 2, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color="gray", width=.7, dash="dot"), row=2, col=1)
    fig.add_trace(go.Bar(x=idx, y=mh.loc[idx], marker_color=np.where(mh.loc[idx] >= 0, "#1a9c53", "#d64545"),
                         showlegend=False), 3, 1)
    fig.add_trace(go.Scatter(x=idx, y=ml.loc[idx], line=dict(color="#2f6fdb", width=1.1), showlegend=False), 3, 1)
    fig.add_trace(go.Scatter(x=idx, y=ms.loc[idx], line=dict(color="#f39c12", width=1.1), showlegend=False), 3, 1)
    for s, col in [(k, "#2f6fdb"), (d, "#f39c12"), (j, "#8e44ad")]:
        fig.add_trace(go.Scatter(x=idx, y=s.loc[idx], line=dict(color=col, width=1.1), showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=idx, y=rv.loc[idx], line=dict(color="#1a9c53", width=1.1), showlegend=False), 5, 1)
    fig.add_trace(go.Scatter(x=idx, y=rvs.loc[idx], line=dict(color="#d64545", width=1.1), showlegend=False), 5, 1)
    fig.update_layout(height=820, margin=dict(l=8, r=8, t=30, b=8), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.03, x=0, font=dict(size=10)), dragmode="pan")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_annotations(font_size=10)
    return fig


with tab_chart:
    labels = [f"{r.Name} ({r.Code}) – {int(r.Score)}/12" for r in buy.itertuples()]
    pick = st.selectbox("Stock", labels)
    row = buy.iloc[labels.index(pick)]
    st.plotly_chart(chart(hist[f"{row['Code']}.KL"], row), width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False})

with tab_table:
    st.dataframe(buy[["Code", "Name", "Close", "Score", "Entry", "Entry_Max", "Stop_Loss", "Target",
                      "Reward_Risk", "RSI", "LastVol", "AvgVol20"]], hide_index=True, width="stretch")

st.caption("Entry = buy on pullback · Max buy = don't chase above · Prices rounded to RM0.005 tick. "
           "Data: TradingView screener + Yahoo Finance (end of day). Not financial advice.")
