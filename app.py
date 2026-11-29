import streamlit as st
import yfinance as yf
import pandas as pd
import requests
from bs4 import BeautifulSoup
import re
import sqlite3
import json
from datetime import datetime
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Swing Trading Agent", layout="wide")
st.title("🤖 AI Swing Trading Agent")
st.caption("Chat naturally, paste Screener.in links or tweets, and ask follow-ups—with full memory.")

# --- 1. Persistent SQLite Memory (Survives Mobile Browser Refreshes) ---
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

# --- 2. Core Technical Analysis Engine ---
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

def _analyze_symbols(symbol_list: list, min_price: float = 20.0, max_price: float = 25000.0,
                     min_atr_pct: float = 1.5, min_vol_ratio: float = 1.0,
                     rr_ratio: float = 2.5, require_uptrend: bool = True) -> list:
    if not symbol_list:
        return []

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

    nifty = yf.download("^NSEI", period="6mo", interval="1d", progress=False, auto_adjust=True)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty_1m_ret = float((nifty["Close"].iloc[-1] / nifty["Close"].iloc[-21] - 1) * 100)

    raw = yf.download(formatted, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)
    results = []

    for sym in formatted:
        try:
            df = raw[sym].dropna() if len(formatted) > 1 else raw.dropna()
            if len(df) < 60:
                continue

            close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
            curr_price = float(close.iloc[-1])

            if not (min_price <= curr_price <= max_price):
                continue

            sma_50 = float(close.rolling(50).mean().iloc[-1])
            if require_uptrend and curr_price < sma_50:
                continue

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
            daily_vol_ratio = curr_vol / avg_vol_20 if avg_vol_20 > 0 else 0

            if daily_vol_ratio < min_vol_ratio:
                continue

            stock_1m_ret = (curr_price / float(close.iloc[-21]) - 1) * 100
            rs_vs_nifty = stock_1m_ret - nifty_1m_ret

            stop_loss = round(curr_price - (1.5 * atr_14), 2)
            risk_per_share = curr_price - stop_loss
            target_price = round(curr_price + (risk_per_share * rr_ratio), 2)
            target_gain_pct = round(((target_price - curr_price) / curr_price) * 100, 1)
            score = round((atr_pct * 20) + (daily_vol_ratio * 25) + (rs_vs_nifty * 1.5), 1)

            results.append({
                "Symbol": sym.replace(".NS", "").replace(".BO", ""),
                "Price": round(curr_price, 2),
                "Avg_Daily_Move_Pct": round(atr_pct, 2),
                "Daily_Vol_Spike_x": round(daily_vol_ratio, 2),
                "1M_vs_Nifty_Pct": round(rs_vs_nifty, 2),
                "Stop_Loss": stop_loss,
                "Target": target_price,
                "Target_Gain_Pct": target_gain_pct,
                "Score": score
            })
        except Exception:
            continue

    results.sort(key=lambda x: x["Score"], reverse=True)
    return results

# --- 3. Agent Tools (Gemini Calls These Automatically Based on Your Prompts) ---
def scan_screener_url(url: str, min_price: float = 20.0, max_price: float = 25000.0,
                      min_atr_pct: float = 1.5, min_vol_ratio: float = 1.0) -> str:
    """Fetches stocks from a public Screener.in URL, saves the URL to memory, and ranks top swing setups."""
    save_screener_link(url)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    clean_base = url.split("?")[0].rstrip("/") + "/"
    symbols = []

    for page in range(1, 4):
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

    if not symbols:
        return json.dumps({"error": "Could not extract stocks. Ensure the Screener.in URL is public."})

    ranked = _analyze_symbols(symbols, min_price, max_price, min_atr_pct, min_vol_ratio)
    return json.dumps({
        "total_fetched_from_screener": len(symbols),
        "qualifying_setups_count": len(ranked),
        "top_picks": ranked[:10]
    })


def analyze_pasted_tweets_or_text(raw_text: str, min_price: float = 20.0, max_price: float = 25000.0,
                                  min_atr_pct: float = 1.2, min_vol_ratio: float = 0.8) -> str:
    """Extracts stock symbols from pasted tweets or market notes and checks their live technicals, ATR move, and volume."""
    tagged = re.findall(r"[\$#]([A-Za-z]{2,15})\b", raw_text)
    caps = re.findall(r"\b([A-Z]{2,15})\b", raw_text)
    candidates = []
    for t in [x.upper() for x in tagged] + caps:
        if t not in STOPWORDS and t not in candidates:
            candidates.append(t)

    if not candidates:
        return json.dumps({"error": "No stock symbols detected in the pasted text."})

    ranked = _analyze_symbols(candidates, min_price, max_price, min_atr_pct, min_vol_ratio)
    return json.dumps({
        "extracted_candidates": candidates,
        "qualifying_setups": ranked
    })


def check_specific_stocks(symbols: list[str], require_uptrend: bool = False) -> str:
    """Checks live price, ATR daily move %, volume spike, stop-loss, and target for specific stock symbols."""
    ranked = _analyze_symbols(
        symbols, min_price=1.0, max_price=100000.0,
        min_atr_pct=0.1, min_vol_ratio=0.1, require_uptrend=require_uptrend
    )
    return json.dumps({"stock_analysis": ranked})


# --- 4. Sidebar: API Key & Memory Controls ---
with st.sidebar:
    st.header("🔑 Agent Settings & Memory")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    gemini_key = st.text_input("Gemini API Key", value=default_key, type="password")

    saved_urls = get_saved_links()
    if saved_urls:
        st.subheader("📌 Saved Screener.in Links")
        for u in saved_urls[:5]:
            st.caption(u)

    if st.button("🗑️ Clear Chat Memory", use_container_width=True):
        clear_memory()
        st.session_state.messages = []
        st.rerun()

# --- 5. Chat UI & Memory Loop ---
if "messages" not in st.session_state:
    st.session_state.messages = load_messages()

if not st.session_state.messages:
    welcome = (
        "Hi! I'm your **Swing Trading Agent**. You can:\n"
        "- Paste any **Screener.in URL** (e.g., `https://www.screener.in/screens/...`) and tell me your price range.\n"
        "- Paste **tweets or Telegram/X posts** and ask me to filter the strongest setups.\n"
        "- Ask follow-ups like *'Compare the top 2 stocks from earlier'* or *'Check TRENT, IREDA, and HAL'*."
    )
    st.session_state.messages.append({"role": "assistant", "content": welcome})
    save_message("assistant", welcome)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

SYSTEM_PROMPT = """
You are an expert Indian equities (NSE/BSE) swing-trading assistant with memory of the entire conversation.
You have tools to:
1. `scan_screener_url`: Fetch and rank stocks from any public Screener.in URL pasted by the user (or previously saved in chat).
2. `analyze_pasted_tweets_or_text`: Extract stock tickers from tweets/social posts pasted by the user and validate them with live price, ATR%, and volume surge data.
3. `check_specific_stocks`: Analyze specific stock symbols mentioned by the user.

Rules:
- When the user pastes a Screener.in link, call `scan_screener_url` immediately (apply any price filters like 'under 500' or '100 to 300' that the user requested).
- When the user pastes tweets or news snippets, call `analyze_pasted_tweets_or_text`.
- Present qualifying stocks in a clean Markdown table showing Symbol, Price (₹), Avg Daily Move (%), Volume Spike (x), Stop Loss (₹), Target (₹), and Score, followed by concise, actionable takeaways on the top 2–3 setups.
- Remember all prior results and links in the chat history so you can answer follow-up questions accurately without re-asking the user.
"""

if prompt := st.chat_input("Paste a Screener.in link, paste tweets, or ask a follow-up..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    if not gemini_key:
        err = "Please enter your **Gemini API Key** in the left sidebar (`>` arrow at top-left on mobile) to activate the agent."
        st.session_state.messages.append({"role": "assistant", "content": err})
        save_message("assistant", err)
        with st.chat_message("assistant"):
            st.markdown(err)
    else:
        with st.chat_message("assistant"):
            with st.spinner("Agent thinking & running market tools..."):
                try:
                    client = genai.Client(api_key=gemini_key)

                    # Build conversation history so the agent remembers prior turns
                    history_contents = []
                    for m in st.session_state.messages[-16:]:
                        role = "user" if m["role"] == "user" else "model"
                        history_contents.append(
                            types.Content(role=role, parts=[types.Part.from_text(text=m["content"])])
                        )

                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=history_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            tools=[scan_screener_url, analyze_pasted_tweets_or_text, check_specific_stocks],
                            temperature=0.2
                        )
                    )
                    reply = response.text or "Done."
                except Exception as e:
                    reply = f"Agent encountered an error: `{e}`"

                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                save_message("assistant", reply)
