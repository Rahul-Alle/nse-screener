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

st.set_page_config(page_title="Pro Swing, News & Core Trading Agent", layout="wide")
st.title("📈 Pro Swing, News & Core Trading Agent")
st.caption("Dedicated Sections for Breakouts, News Reversals, Core-Safe Holds, Volume Shockers & AI Memory")

SCREENER_SOURCES = {
    "Top Volume Gainers (1W > 2x 1M Avg)": "https://www.screener.in/screens/612556/volume-gainers/",
    "Companies Creating New Highs": "https://www.screener.in/screens/248440/companies-creating-new-highs/",
    "Strong Quarterly Growth + High ROCE": "https://www.screener.in/screens/71064/bullish-stocks/",
    "Custom Screener.in URL": ""
}

CATALYST_KEYWORDS = {
    "order", "contract", "win", "bagged", "approval", "usfda", "nod", "clearance",
    "profit", "results", "q1", "q2", "q3", "q4", "surge", "rally", "breakout",
    "target", "buy", "upgrade", "acquisition", "merger", "expansion", "capex",
    "defence", "export", "dividend", "bonus", "qip", "fii", "bulk", "block"
}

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

# --- 2. Market Regime Health Check ---
@st.cache_data(ttl=900)
def get_market_regime():
    nifty = yf.download("^NSEI", period="6mo", interval="1d", progress=False, auto_adjust=True)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    close = nifty["Close"]
    curr = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    ret_1m = float((curr / close.iloc[-21] - 1) * 100)

    if curr > ema20 and curr > sma50:
        status = "🟢 BULLISH (Nifty above 20 EMA & 50 SMA — Full Position Size)"
    elif curr > sma50:
        status = "🟡 CAUTIOUS (Nifty above 50 SMA but below 20 EMA — Be Selective)"
    else:
        status = "🔴 BEARISH (Nifty below 50 SMA — Half Size & Strict Stop-Loss)"
    return status, ret_1m


# --- 3. Live News & Fundamental Quick-Check ---
@st.cache_data(ttl=900)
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


def score_news_catalyst(articles: list) -> tuple[int, str]:
    if not articles:
        return 0, "Technical / Volume Move"
    hits = []
    for a in articles:
        words = set(re.findall(r"[a-z0-9]+", a["title"].lower()))
        matched = words.intersection(CATALYST_KEYWORDS)
        hits.extend(matched)
    unique_hits = list(dict.fromkeys(hits))
    if unique_hits:
        return min(len(unique_hits) * 10, 30), f"Hot News ({', '.join(unique_hits[:3])})"
    return 5, "In News"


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


# --- 4. NSE & Screener Data Fetchers ---
@st.cache_data(ttl=600)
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

    return symbols[:130]


@st.cache_data(ttl=1200)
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


# --- 5. Analysis Engine ---
def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0


@st.cache_data(ttl=600)
def analyze_stocks(symbol_list: list, min_price: float, max_price: float,
                   min_atr_pct: float, min_vol_ratio: float,
                   max_rsi: float = 80.0, min_close_pos: float = 0.50,
                   risk_per_trade_inr: float = 1000.0,
                   sort_mode: str = "Hybrid Swing Score",
                   require_uptrend: bool = True,
                   allow_news_reversal_override: bool = True) -> pd.DataFrame:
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

    _, nifty_1m_ret = get_market_regime()
    raw = yf.download(formatted, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)
    results = []

    for sym in formatted:
        try:
            df = raw[sym].dropna() if len(formatted) > 1 else raw.dropna()
            if len(df) < 60:
                continue

            close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
            curr_price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            day_high = float(high.iloc[-1])
            day_low = float(low.iloc[-1])

            if not (min_price <= curr_price <= max_price):
                continue

            sma_50 = float(close.rolling(50).mean().iloc[-1])
            is_uptrend = curr_price >= sma_50

            avg_vol_20 = float(vol.iloc[-21:-1].mean())
            curr_vol = float(vol.iloc[-1])
            vol_spike = curr_vol / avg_vol_20 if avg_vol_20 > 0 else 0

            day_change_pct = ((curr_price - prev_close) / prev_close) * 100
            day_range = day_high - day_low
            close_pos = ((curr_price - day_low) / day_range) if day_range > 0 else 0.5

            is_reversal_override = (
                not is_uptrend
                and allow_news_reversal_override
                and day_change_pct >= 4.0
                and vol_spike >= 1.5
                and close_pos >= 0.60
            )

            if require_uptrend and not is_uptrend and not is_reversal_override:
                continue

            rsi_14 = compute_rsi(close, 14)
            if rsi_14 > max_rsi:
                continue

            if close_pos < min_close_pos:
                continue

            tr = pd.concat([
                high - low
