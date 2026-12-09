# Bursa Penny Screener – mobile web app

Screens Bursa Malaysia stocks priced RM0.15–0.50 using EMA, Bollinger, RSI, RVI, MACD and KDJ,
and lists potential BUY candidates with entry, max buy, stop loss and target.

## Option A – Free online (use anywhere on your phone)  ← recommended
1. Create a free GitHub account → New repository (e.g. `bursa-screener`, Public).
2. Upload all files in this folder (app.py, bursa_penny_screener.py, requirements.txt, .streamlit/config.toml).
3. Go to https://share.streamlit.io → sign in with GitHub → **Create app** → pick the repo, branch `main`,
   main file `app.py` → **Deploy**. After 2–3 minutes you get a link like `https://bursa-screener.streamlit.app`.
4. Open the link on your phone:
   - Android (Chrome): ⋮ menu → **Add to Home screen**
   - iPhone (Safari): Share → **Add to Home Screen**
   It now opens like an app.

Note: a free Streamlit app sleeps after a few days unused; just tap "Wake up" when you open it.

## Option B – Run on your PC, use on phone over office/home Wi-Fi
```
pip install -r requirements.txt
streamlit run app.py
```
Open the "Network URL" it prints (e.g. http://192.168.1.20:8501) on your phone (same Wi-Fi). Allow Python through
Windows Firewall if asked.

## Using it
- Tap **Scan now** (first scan 1–3 min, then cached for 1 hour). **Refresh** downloads fresh prices.
- **Settings**: price range, min score (out of 12), min volume, min reward:risk, or your own stock codes.
- **Buy list** cards: Entry (buy on pullback), Max buy (don't chase above), Stop, Target.
- **Chart** tab: candles + EMA 9/21/50 + Bollinger + entry/stop/target lines, with RSI, MACD, KDJ, RVI panels.
- Add `?demo=1` to the link to try it with simulated data.

The command-line version still works: `python bursa_penny_screener.py`.

Data: TradingView screener + Yahoo Finance (end of day). Technical screening only, not financial advice.
