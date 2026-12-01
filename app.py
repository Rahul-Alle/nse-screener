import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import re
import sqlite3
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Swing & Core Trading Agent", layout="wide")
st.title("📈 AI Swing & Core Trading Agent")
st.caption("Today's Session Scanner + Fundamental Safety + Live News + Auto-Tested Gemini Models")

SCREENER_SOURCES = {
    "Top Volume Gainers (1W > 2x 1M Avg)": "https://www.screener.in/screens/612556/volume-gainers/",
    "Companies Creating New Highs": "https://www.screener.in/screens/248440/companies-creating-new-highs/",
    "Strong Quarterly Growth + High ROCE": "https://www.screener.in/screens/71064/bullish-stocks/",
    "Custom Screener.in URL": ""
}

CANDIDATE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen"
]

# --- 1. Persistent SQLite Memory ---
DB_PATH = "agent_memory.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT,
            content TEXT,
            timestamp TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS saved_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT UNIQUE,
            added_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def load_messages():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content FROM chat_history ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    return [{"role": r, "content": m} for r, m in rows]

def save_message(role: str, content: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat_history (role, content, timestamp) VALUES (?, ?, ?)",
        (role, content, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

def clear_memory():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM chat_history")
    conn.commit()
    conn.close()

def save_screener_link(url: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT OR IGNORE INTO saved_links (url, added_at) VALUES (?, ?)",
        (url, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

def get_saved_links() -> list:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT url FROM saved_links ORDER BY id DESC")
    rows = [r[0] for r in c.fetchall()]
    conn.close()
    return rows

init_db()

# --- 2. Live Model Tester (Eliminates 404 / Dead Model Errors) ---
@st.cache_data(ttl=1800)
def probe_working_models(api_key: str) -> tuple[list, dict]:
    """Tests each candidate Gemini model 2 times and returns working model IDs + status log."""
    if not api_key:
        return [], {}
    client = genai.Client(api_key=api_key)
    working = []
    status_log = {}

    for model_id in CANDIDATE_GEMINI_MODELS:
        ok = False
        last_err = ""
        for _ in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents="Reply with OK",
                    config=types.GenerateContentConfig(max_output_tokens=5, temperature=0.0)
                )
                if resp and resp.text:
                    ok = True
                    break
            except Exception as e:
                last_err = str(e)
                if "404" in last_err or "NOT_FOUND" in last_err:
                    break
                time.sleep(1)
        if ok:
            working.append(model_id)
            status_log[model_id] = "✅ Working"
        else:
            short_err = "404 Not Found" if ("404" in last_err or "NOT_FOUND" in last_err) else "Busy / Unavailable"
            status_log[model_id] = f"❌ {short_err}"

    return working, status_log


# --- 3. Today-Aware Market Regime & Intraday-to-Daily Stitcher ---
def _get_latest_session_series(ticker_str: str) -> pd.DataFrame:
    """
    Fetches 6 months of daily OHLCV and stitches today's 15-minute candles if the daily bar
    has not rolled over to the newest trading session yet.
    """
    tkr = yf.Ticker(ticker_str)
    daily = tkr.history(period="6mo", interval="1d", auto_adjust=True)
    if daily.empty:
        return daily

    daily.index = pd.to_datetime(daily.index).tz_localize(None).normalize()
    daily = daily[~daily.index.duplicated(keep="last")]

    try:
        intra = tkr.history(period="2d", interval="15m", auto_adjust=True)
        if not intra.empty:
            intra.index = pd.to_datetime(intra.index).tz_localize(None)
            latest_intra_day = intra.index[-1].normalize()
            if latest_intra_day > daily.index[-1]:
                day_slice = intra[intra.index.normalize() == latest_intra_day]
                new_row = pd.DataFrame({
                    "Open": [float(day_slice["Open"].iloc[0])],
                    "High": [float(day_slice["High"].max())],
                    "Low": [float(day_slice["Low"].min())],
                    "Close": [float(day_slice["Close"].iloc[-1])],
                    "Volume": [float(day_slice["Volume"].sum())]
                }, index=[latest_intra_day])
                daily = pd.concat([daily, new_row])
    except Exception:
        pass

    return daily


@st.cache_data(ttl=120)
def get_market_regime():
    nifty = _get_latest_session_series("^NSEI")
    close = nifty["Close"].dropna()
    latest_market_date = close.index[-1].strftime("%Y-%m-%d")
    curr = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    ret_1m = float((curr / close.iloc[-21] - 1) * 100)

    if curr > ema20 and curr > sma50:
        status = f"🟢 BULLISH (Nifty above 20 EMA & 50 SMA | Session: {latest_market_date})"
    elif curr > sma50:
        status = f"🟡 CAUTIOUS (Nifty above 50 SMA, below 20 EMA | Session: {latest_market_date})"
    else:
        status = f"🔴 BEARISH (Nifty below 50 SMA | Session: {latest_market_date})"
    return status, ret_1m, latest_market_date


# --- 4. Live News & Fundamental Quick-Check ---
@st.cache_data(ttl=300)
def fetch_stock_news(symbol_or_name: str, max_items: int = 3) -> list:
    query = urllib.parse.quote(f"{symbol_or_name} share price NSE stock news")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    articles = []
    try:
        resp = requests.get(rss_url, timeout=8)
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:max_items]:
                title = item.findtext("title", "").strip()
                link = item.findtext("link", "").strip()
                pub_date = item.findtext("pubDate", "").strip()
                source_el = item.find("source")
                source_name = source_el.text.strip() if source_el is not None and source_el.text else "News"
                articles.append({
                    "title": title,
                    "source": source_name,
                    "date": pub_date[:16],
                    "url": link
                })
    except Exception:
        pass
    return articles


@st.cache_data(ttl=3600)
def check_fundamental_safety(yf_symbol: str) -> str:
    try:
        info = yf.Ticker(yf_symbol).info
        roe = info.get("returnOnEquity")
        rev_growth = info.get("revenueGrowth")
        dte = info.get("debtToEquity")

        score = 0
        if roe is not None and roe >= 0.12:
            score += 1
        if rev_growth is not None and rev_growth >= 0.08:
            score += 1
        if dte is None or dte <= 80:
            score += 1

        return "✅ CORE-SAFE" if score >= 2 else "⚡ SWING-ONLY"
    except Exception:
        return "⚡ SWING-ONLY"


# --- 5. NSE & Screener Data Fetchers ---
@st.cache_data(ttl=120)
def fetch_nse_live_movers() -> list:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/market-data/top-gainers-loosers"
    }
    symbols = []
    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=8)
        resp = session.get(
            "https://www.nseindia.com/api/live-analysis-variations?index=gainers",
            headers=headers,
            timeout=10
        )
        if resp.status_code == 200:
            data = resp.json()
            for bucket in ["NIFTY", "BANKNIFTY", "FOSec", "allSec"]:
                for row in data.get(bucket, {}).get("data", []):
                    sym = row.get("symbol", "").strip().upper()
                    if sym and f"{sym}.NS" not in symbols:
                        symbols.append(f"{sym}.NS")
    except Exception:
        pass

    for url in [
        "https://www.screener.in/screens/612556/volume-gainers/",
        "https://www.screener.in/screens/248440/companies-creating-new-highs/"
    ]:
        for s in fetch_symbols_from_screener(url, pages=2):
            if s not in symbols:
                symbols.append(s)

    return symbols[:100]


@st.cache_data(ttl=300)
def fetch_symbols_from_screener(base_url: str, pages: int = 3) -> list:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    clean_base = base_url.split("?")[0].rstrip("/") + "/"
    symbols = []
    for page in range(1, pages + 1):
        try:
            resp = requests.get(f"{clean_base}?page={page}", headers=headers, timeout=12)
            if resp.status_code != 200:
                break
            soup = BeautifulSoup(resp.text, "html.parser")
            table = soup.find("table", class_="data-table")
            if not table:
                break
            found = 0
            for link in table.find_all("a", href=True):
                match = re.match(r"^/company/([^/]+)/", link["href"])
                if match:
                    code = match.group(1).strip().upper()
                    sym = f"{code}.BO" if code.isdigit() else f"{code}.NS"
                    if sym not in symbols:
                        symbols.append(sym)
                        found += 1
            if found == 0:
                break
        except Exception:
            break
    return symbols


# --- 6. Technical Engine With Today-Stitching Fallback ---
def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0


def _download_with_today_fallback(symbols: list, latest_market_date: str, chunk_size: int = 40) -> dict:
    """Downloads daily bars in chunks and stitches today's 15m session bar if daily bar lags."""
    data_map = {}
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        try:
            raw = yf.download(
                chunk, period="6mo", interval="1d",
                group_by="ticker", progress=False, auto_adjust=True, threads=False
            )
            for sym in chunk:
                df = raw.dropna() if len(chunk) == 1 else (
                    raw[sym].dropna() if sym in raw.columns.get_level_values(0) else pd.DataFrame()
                )
                if df.empty:
                    continue
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")]

                # If daily bar hasn't updated to today's session yet, stitch today's 15m data
                if df.index[-1].strftime("%Y-%m-%d") < latest_market_date:
                    stitched = _get_latest_session_series(sym)
                    if not stitched.empty:
                        df = stitched

                data_map[sym] = df
        except Exception:
            continue
    return data_map


@st.cache_data(ttl=120)
def analyze_stocks(symbol_list: list, min_price: float, max_price: float,
                   min_atr_pct: float, min_vol_ratio: float,
                   max_rsi: float = 78.0, min_close_pos: float = 0.55,
                   risk_per_trade_inr: float = 1000.0,
                   sort_mode: str = "Hybrid Swing Score",
                   require_uptrend: bool = True) -> pd.DataFrame:
    if not symbol_list:
        return pd.DataFrame()

    formatted = []
    for s in symbol_list:
        clean = s.strip().upper()
        if not clean:
            continue
        if clean.endswith(".NS") or clean.endswith(".BO"):
            formatted.append(clean)
        elif clean.isdigit():
            formatted.append(f"{clean}.BO")
        else:
            formatted.append(f"{clean}.NS")
    formatted = list(dict.fromkeys(formatted))

    _, nifty_1m_ret, latest_market_date = get_market_regime()
    data_map = _download_with_today_fallback(formatted, latest_market_date, chunk_size=40)
    results = []

    for sym in formatted:
        try:
            df = data_map.get(sym)
            if df is None or len(df) < 55:
                continue

            bar_date = df.index[-1].strftime("%Y-%m-%d")
            if bar_date != latest_market_date:
                continue

            close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
            curr_price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            day_high = float(high.iloc[-1])
            day_low = float(low.iloc[-1])

            if not (min_price <= curr_price <= max_price):
                continue

            sma_50 = float(close.rolling(50).mean().iloc[-1])
            if require_uptrend and curr_price < sma_50:
                continue

            rsi_14 = compute_rsi(close, 14)
            if rsi_14 > max_rsi:
                continue

            day_range = day_high - day_low
            close_pos = ((curr_price - day_low) / day_range) if day_range > 0 else 0.5
            if close_pos < min_close_pos:
                continue

            day_change_pct = ((curr_price - prev_close) / prev_close) * 100

            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            atr_14 = float(tr.rolling(14).mean().iloc[-1])
            atr_pct = (atr_14 / curr_price) * 100

            if atr_pct < min_atr_pct:
                continue

            avg_vol_20 = float(vol.iloc[-21:-1].mean())
            curr_vol = float(vol.iloc[-1])
            vol_spike = curr_vol / avg_vol_20 if avg_vol_20 > 0 else 0

            if vol_spike < min_vol_ratio:
                continue

            atr_5_prev = float(tr.iloc[-6:-1].mean())
            is_coiled_breakout = (atr_5_prev < atr_14 * 0.85) and (vol_spike >= 2.0) and (day_change_pct >= 2.5)
            setup_type = "💥 COILED BREAKOUT" if is_coiled_breakout else "🚀 UPTREND MOMENTUM"

            stock_1m_ret = (curr_price / float(close.iloc[-21]) - 1) * 100
            rs_vs_nifty = stock_1m_ret - nifty_1m_ret

            stop_loss = round(curr_price - (1.2 * atr_14), 2)
            risk_per_share = max(curr_price - stop_loss, 0.5)
            target_price = round(curr_price + (risk_per_share * 2.0), 2)
            qty_to_buy = max(1, int(risk_per_trade_inr // risk_per_share))

            score = round(
                (atr_pct * 20)
                + (vol_spike * 25)
                + (rs_vs_nifty * 1.5)
                + (close_pos * 15),
                1
            )

            results.append({
                "yf_sym": sym,
                "Symbol": sym.replace(".NS", "").replace(".BO", ""),
                "Bar Date": bar_date,
                "Setup Type": setup_type,
                "Price (₹)": round(curr_price, 2),
                "1D Gain (%)": round(day_change_pct, 2),
                "Vol Spike (x)": round(vol_spike, 2),
                "Avg Move/Day (%)": round(atr_pct, 2),
                "RSI (14)": round(rsi_14, 1),
                "Close Strength": f"{int(close_pos * 100)}%",
                "Stop Loss (₹)": stop_loss,
                "3-5D Target (₹)": target_price,
                "Qty (₹" + str(int(risk_per_trade_inr)) + " Risk)": qty_to_buy,
                "Score": score
            })
        except Exception:
            continue

    df_out = pd.DataFrame(results)
    if df_out.empty:
        return df_out

    sort_col_map = {
        "Hybrid Swing Score": "Score",
        "Top Gainers by Price (%)": "1D Gain (%)",
        "Top Gainers by Volume (x)": "Vol Spike (x)"
    }
    sort_col = sort_col_map.get(sort_mode, "Score")
    df_out = df_out.sort_values(by=sort_col, ascending=False).reset_index(drop=True)

    hold_tags = []
    for idx, row in df_out.iterrows():
        if idx < 15:
            hold_tags.append(check_fundamental_safety(row["yf_sym"]))
        else:
            hold_tags.append("—")

    df_out.insert(1, "Hold Type", hold_tags)
    return df_out.drop(columns=["yf_sym"])


def render_section_with_news(sub_df: pd.DataFrame, empty_msg: str):
    if sub_df.empty:
        st.info(empty_msg)
        return
    st.dataframe(sub_df, use_container_width=True, hide_index=True)
    st.markdown("**📰 Live News Headlines & Sources (Top Picks in This Section):**")
    for _, row in sub_df.head(4).iterrows():
        sym = row["Symbol"]
        with st.expander(f"**{sym}** — ₹{row['Price (₹)']} ({row['1D Gain (%)']:+}% | {row['Vol Spike (x)']}x Vol | {row['Hold Type']})", expanded=False):
            news_list = fetch_stock_news(sym, max_items=3)
            if not news_list:
                st.caption("No breaking headlines found today — pure technical/volume move.")
            else:
                for n in news_list:
                    st.markdown(f"- [{n['title']}]({n['url']}) — *{n['source']} ({n['date']})*")


# --- 7. Gemini Agent Tools & Verified Model Fallback ---
STOPWORDS = {
    "THE", "AND", "FOR", "WITH", "THIS", "THAT", "FROM", "HAVE", "WILL", "WHAT",
    "BUY", "SELL", "HOLD", "LONG", "SHORT", "TARGET", "STOP", "LOSS", "HIGH",
    "LOW", "OPEN", "CLOSE", "TODAY", "WEEK", "MONTH", "YEAR", "STOCK", "STOCKS",
    "SHARE", "SHARES", "MARKET", "NIFTY", "SENSEX", "BANKNIFTY", "FINNIFTY",
    "NSE", "BSE", "IPO", "CMP", "AVG", "VOL", "VOLUME", "BREAKOUT", "SWING",
    "TRADE", "TRADING", "PROFIT", "BOOK", "EXIT", "ENTRY", "ALERT", "UPDATE",
    "NEWS", "Q1", "Q2", "Q3", "Q4", "FY25", "FY26", "FY27", "YOY", "QOQ",
    "EBITDA", "PAT", "ROE", "ROCE", "PE", "PB", "EPS", "RSI", "MACD", "EMA",
    "SMA", "ATR", "ADX", "VWAP", "FII", "DII", "SEBI", "RBI", "INR", "USD",
    "HTTP", "HTTPS", "WWW", "COM", "SCREENER"
}

def tool_get_top_gainers_and_news(sort_by: str = "price", min_price: float = 20.0, max_price: float = 25000.0) -> str:
    symbols = fetch_nse_live_movers()
    mode = "Top Gainers by Volume (x)" if "vol" in sort_by.lower() else "Top Gainers by Price (%)"
    df = analyze_stocks(symbols, min_price, max_price, min_atr_pct=1.0, min_vol_ratio=0.8, max_rsi=80.0, min_close_pos=0.45, sort_mode=mode, require_uptrend=True)
    if df.empty:
        return json.dumps({"error": "No gainers matched the criteria."})
    top_rows = df.head(8).to_dict(orient="records")
    for row in top_rows[:5]:
        row["latest_news"] = fetch_stock_news(row["Symbol"], max_items=2)
    return json.dumps({"ranked_by": mode, "top_movers": top_rows})


def tool_scan_screener_url(url: str = "", min_price: float = 20.0, max_price: float = 25000.0) -> str:
    target_url = url.strip() if url and url.strip() else SCREENER_SOURCES["Top Volume Gainers (1W > 2x 1M Avg)"]
    save_screener_link(target_url)
    symbols = fetch_symbols_from_screener(target_url, pages=3)
    df = analyze_stocks(symbols, min_price, max_price, min_atr_pct=1.2, min_vol_ratio=0.8, sort_mode="Hybrid Swing Score", require_uptrend=True)
    if df.empty:
        return json.dumps({"error": "No qualifying setups found on that Screener link."})
    top_rows = df.head(8).to_dict(orient="records")
    for row in top_rows[:5]:
        row["latest_news"] = fetch_stock_news(row["Symbol"], max_items=2)
    return json.dumps({"screener_url": target_url, "top_picks": top_rows})


def tool_analyze_specific_or_tweeted_stocks(text_or_symbols: str) -> str:
    tagged = re.findall(r"[\$#]([A-Za-z]{2,15})\b", text_or_symbols)
    caps = re.findall(r"\b([A-Z]{2,15})\b", text_or_symbols)
    candidates = []
    for t in [x.upper() for x in tagged] + caps:
        if t not in STOPWORDS and t not in candidates:
            candidates.append(t)

    df = analyze_stocks(candidates, min_price=1.0, max_price=100000.0, min_atr_pct=0.1, min_vol_ratio=0.1, max_rsi=100.0, min_close_pos=0.0, require_uptrend=False)
    records = df.to_dict(orient="records") if not df.empty else []
    for row in records[:5]:
        row["latest_news"] = fetch_stock_news(row["Symbol"], max_items=3)
    return json.dumps({"analyzed_stocks": records})


def generate_agent_reply(client, contents, system_instruction, working_models: list):
    models_to_try = working_models if working_models else CANDIDATE_GEMINI_MODELS
    last_error = None
    for model_name in models_to_try:
        for _ in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        tools=[
                            tool_get_top_gainers_and_news,
                            tool_scan_screener_url,
                            tool_analyze_specific_or_tweeted_stocks
                        ],
                        temperature=0.2
                    )
                )
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                if any(code in err_str for code in ["503", "UNAVAILABLE", "429"]):
                    time.sleep(2)
                    continue
                raise e
    raise last_error


# --- 8. Market Regime Banner & Sidebar ---
regime_banner, _, latest_bar_date = get_market_regime()
st.info(f"**Market Regime:** {regime_banner}")

with st.sidebar:
    st.header("🔑 API Key & Model Health")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    gemini_key = st.text_input("Gemini API Key", value=default_key, type="password")

    working_models = []
    if gemini_key:
        working_models, model_statuses = probe_working_models(gemini_key)
        with st.expander("🧪 Gemini Model Status", expanded=True):
            for m_id, m_stat in model_statuses.items():
                st.caption(f"`{m_id}`: {m_stat}")
            if st.button("🔁 Re-Test Models", use_container_width=True):
                probe_working_models.clear()
                st.rerun()

    if st.button("🔄 Force Refresh Today's Market Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    saved_urls = get_saved_links()
    if saved_urls:
        st.subheader("📌 Saved Screener Links")
        for u in saved_urls[:5]:
            st.caption(u)

    if st.button("🗑️ Clear Chat Memory", use_container_width=True):
        clear_memory()
        st.session_state.messages = []
        st.rerun()


# --- 9. Main UI: Two Top Tabs ---
tab_scan, tab_chat = st.tabs(["⚡ One-Click Scanner", "🤖 AI Chat Agent (With Memory)"])

with tab_scan:
    col1, col2 = st.columns(2)
    with col1:
        scan_source = st.selectbox(
            "Data Source",
            ["Live NSE + Screener Top Movers"] + list(SCREENER_SOURCES.keys())
        )
    with col2:
        rank_by = st.selectbox(
            "Primary Sort Order",
            ["Hybrid Swing Score", "Top Gainers by Price (%)", "Top Gainers by Volume (x)"]
        )

    custom_url = ""
    if scan_source == "Custom Screener.in URL":
        custom_url = st.text_input("Paste Public Screener.in URL", placeholder="https://www.screener.in/screens/...")

    with st.expander("⚙️ Accuracy, RSI & Risk Filters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            p_min = st.number_input("Min Price (₹)", 10, 50000, 50, 10)
        with c2:
            p_max = st.number_input("Max Price (₹)", 50, 100000, 10000, 50)
        with c3:
            risk_inr = st.number_input("Max Risk / Trade (₹)", 200, 50000, 1000, 100)

        min_atr = st.slider("Min Avg Daily Move / ATR (%)", 0.5, 6.0, 1.5, 0.2)
        min_vol = st.slider("Min Volume Spike (x 20-day Avg)", 0.5, 5.0, 1.2, 0.1)
        max_rsi = st.slider("Max 14-Day RSI (Avoid Overbought Exhaustion)", 60, 95, 76, 2)
        min_close_pos = st.slider("Min Candle Close Strength (% of Day's Range)", 0, 90, 60, 5) / 100.0
        req_uptrend = st.checkbox("Require Uptrend (Price > 50 SMA)", value=True)

    if st.button("🚀 Run Full Market Scan Now", use_container_width=True, type="primary"):
        get_market_regime.clear()
        fetch_nse_live_movers.clear()
        analyze_stocks.clear()
        _, _, latest_bar_date = get_market_regime()

        with st.spinner(f"Fetching today's session data ({latest_bar_date}), volume spikes & fundamentals..."):
            if scan_source == "Live NSE + Screener Top Movers":
                raw_syms = fetch_nse_live_movers()
            elif scan_source == "Custom Screener.in URL":
                raw_syms = fetch_symbols_from_screener(custom_url, pages=3) if custom_url.strip() else []
            else:
                raw_syms = fetch_symbols_from_screener(SCREENER_SOURCES[scan_source], pages=3)

            df_results = analyze_stocks(
                raw_syms, p_min, p_max, min_atr, min_vol,
                max_rsi=max_rsi, min_close_pos=min_close_pos,
                risk_per_trade_inr=risk_inr, sort_mode=rank_by,
                require_uptrend=req_uptrend
            )
            st.session_state.latest_scan_df = df_results

            if not df_results.empty:
                top_5_summary = df_results.head(5).to_markdown(index=False)
                save_message("assistant", f"**Latest Scan ({latest_bar_date} | {rank_by}):**\n\n{top_5_summary}")
                st.session_state.messages = load_messages()

    if "latest_scan_df" in st.session_state:
        df_all = st.session_state.latest_scan_df
        if df_all.empty:
            st.warning(f"No stocks matched for {latest_bar_date}. Try lowering Min Volume Spike or Min Close Strength.")
        else:
            df_coiled = df_all[df_all["Setup Type"] == "💥 COILED BREAKOUT"].reset_index(drop=True)
            df_core = df_all[df_all["Hold Type"] == "✅ CORE-SAFE"].reset_index(drop=True)
            df_vol = df_all.sort_values(by="Vol Spike (x)", ascending=False).reset_index(drop=True)
            df_price = df_all.sort_values(by="1D Gain (%)", ascending=False).reset_index(drop=True)

            st.success(
                f"Session Date: **{latest_bar_date}** | Total Setups: **{len(df_all)}** | "
                f"💥 Breakouts: **{len(df_coiled)}** | "
                f"✅ Core-Safe: **{len(df_core)}**"
            )

            sec_all, sec_brk, sec_core, sec_vol, sec_price = st.tabs([
                f"🏆 All ({len(df_all)})",
                f"💥 Breakouts ({len(df_coiled)})",
                f"✅ Core-Safe ({len(df_core)})",
                f"📊 Top Volume ({len(df_vol)})",
                f"📈 Top Price Gain ({len(df_price)})"
            ])

            with sec_all:
                render_section_with_news(df_all, "No setups found.")

            with sec_brk:
                st.caption("Tight-range consolidations breaking out on 2x+ volume.")
                render_section_with_news(df_coiled, "No coiled breakouts triggered.")

            with sec_core:
                st.caption("Fundamentally strong companies (ROE ≥ 12%, growth, low debt) safe to hold long-term.")
                render_section_with_news(df_core, "No CORE-SAFE stocks matched today's technical filters.")

            with sec_vol:
                st.caption("Ranked strictly by highest abnormal volume surge vs 20-day average.")
                render_section_with_news(df_vol, "No volume shockers found.")

            with sec_price:
                st.caption("Ranked strictly by highest 1-day percentage price gain.")
                render_section_with_news(df_price, "No price gainers found.")

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = load_messages()

    if not st.session_state.messages:
        welcome = (
            "Hi! Ask me anything or follow up on your One-Click Scan:\n"
            "- *'List top gainers today by volume and tell me the news reason'*\n"
            "- *'Check NAHARSPING, CENTENKA, OMINFRAL'*\n"
            "- Paste any **Screener.in URL** or **tweets** to filter setups."
        )
        st.session_state.messages.append({"role": "assistant", "content": welcome})
        save_message("assistant", welcome)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    SYSTEM_PROMPT = """
    You are an expert Indian equities (NSE/BSE) swing-trading assistant with persistent memory.
    The user trades 3-5 day momentum swings and holds fundamentally solid ('CORE-SAFE') stocks longer if they consolidate.
    You have tools to:
    1. `tool_get_top_gainers_and_news`: Fetch today's top NSE/Screener gainers ranked by 'price' or 'volume' along with live news headlines.
    2. `tool_scan_screener_url`: Scan any Screener.in URL and return top setups + news.
    3. `tool_analyze_specific_or_tweeted_stocks`: Analyze specific tickers or pasted tweets and attach live news reasons.

    Rules:
    - Always include clickable Markdown source links `[Headline](url)` from `latest_news` when explaining why a stock moved.
    - Explain the `Setup Type` and `Hold Type` (`CORE-SAFE` vs `SWING-ONLY`).
    - Use conversation memory so follow-up questions about previously scanned stocks work seamlessly.
    """

    if prompt := st.chat_input("Ask for top gainers, news reasons, or paste links/tweets..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        save_message("user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        if not gemini_key:
            err = "Please enter your **Gemini API Key** in the left sidebar (`>>` icon at top-left) or Streamlit Secrets."
            st.session_state.messages.append({"role": "assistant", "content": err})
            save_message("assistant", err)
            with st.chat_message("assistant"):
                st.markdown(err)
        else:
            with st.chat_message("assistant"):
                with st.spinner("Checking live market movers & news sources..."):
                    try:
                        client = genai.Client(api_key=gemini_key)
                        history_contents = []
                        for m in st.session_state.messages[-12:]:
                            role = "user" if m["role"] == "user" else "model"
                            history_contents.append(
                                types.Content(role=role, parts=[types.Part.from_text(text=m["content"])])
                            )
                        response = generate_agent_reply(client, history_contents, SYSTEM_PROMPT, working_models)
                        reply = response.text or "Done."
                    except Exception as e:
                        reply = f"Agent encountered an error: `{e}`"

                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    save_message("assistant", reply)
