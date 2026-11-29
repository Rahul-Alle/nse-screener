import time
import requests
import pyotp
from datetime import datetime
from SmartApi import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

# --- 1. Credentials (Store in Environment Variables or Streamlit Secrets) ---
API_KEY = "AIzaSyDHZvgPzumHxjc87dWdGAWwffzHozCgbFc"
CLIENT_CODE = "A222572"
PIN = "5040"
TOTP_SECRET = "J3LY7FXFYF5ZX3TPVE3GGUWUQY"

TG_BOT_TOKEN = "9115116710:AAEGB19pTDcMyR3cfBS1h_Z-4b_Cz2GzQBs"
TG_CHAT_ID = "8178776439"

# Watchlist: Symbol -> Angel One NSE Equity Token (from OpenAPIScripMaster.json)
WATCHLIST = {
    "3045": "SBIN-EQ",
    "11536": "TCS-EQ",
    "2885": "RELIANCE-EQ",
    "3499": "TATASTEEL-EQ",
    "10666": "PNB-EQ",
    "4668": "BANKBARODA-EQ",
    "11915": "IRFC-EQ",
    "383": "BEL-EQ"
}

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=8)
    except Exception:
        pass

# --- 2. Automated Headless Login ---
smart_api = SmartConnect(api_key=API_KEY)
totp_code = pyotp.TOTP(TOTP_SECRET).now()
session = smart_api.generateSession(CLIENT_CODE, PIN, totp_code)

if not session.get("status"):
    raise RuntimeError(f"SmartAPI Login Failed: {session}")

auth_token = session["data"]["jwtToken"]
feed_token = smart_api.getfeedToken()
send_telegram("✅ *Intraday Agent Online*: SmartAPI session authenticated.")

# --- 3. Opening Range Breakout (ORB) Tracker ---
orb_ranges = {tok: {"high": 0.0, "low": float("inf"), "alerted": False} for tok in WATCHLIST}

def on_data(wsapp, message):
    try:
        token = str(message.get("token", ""))
        if token not in orb_ranges:
            return

        ltp = message.get("last_traded_price", 0) / 100.0  # SmartAPI sends paise
        if ltp <= 0:
            return

        now = datetime.now()
        current_hm = now.hour * 100 + now.minute
        state = orb_ranges[token]
        symbol = WATCHLIST[token]

        # Record 15-min Opening Range (9:15 AM to 9:30 AM IST)
        if 915 <= current_hm < 930:
            if ltp > state["high"]:
                state["high"] = ltp
            if ltp < state["low"]:
                state["low"] = ltp

        # Trigger Breakout Alert after 9:30 AM (up to 2:45 PM)
        elif 930 <= current_hm <= 1445 and not state["alerted"] and state["high"] > 0:
            if ltp > state["high"]:
                state["alerted"] = True
                range_size = max(state["high"] - state["low"], ltp * 0.005)
                stop_loss = round(ltp - range_size, 2)
                target = round(ltp + (range_size * 2.0), 2)

                alert = (
                    f"🚀 *INTRADAY ORB BREAKOUT*\n"
                    f"*Stock:* `{symbol}`\n"
                    f"*Entry (LTP):* ₹{ltp:.2f}\n"
                    f"*15m High:* ₹{state['high']:.2f}\n"
                    f"*Stop Loss:* ₹{stop_loss:.2f}\n"
                    f"*Target (1:2):* ₹{target:.2f}"
                )
                send_telegram(alert)
    except Exception:
        pass

def on_open(wsapp):
    # ExchangeType 1 = NSE Cash Market; Mode 1 = LTP streaming
    token_list = [{"exchangeType": 1, "tokens": list(WATCHLIST.keys())}]
    sws.subscribe("orb_stream", 1, token_list)

def on_error(wsapp, error):
    send_telegram(f"⚠️ *WebSocket Error:* `{error}`")

sws = SmartWebSocketV2(auth_token, API_KEY, CLIENT_CODE, feed_token)
sws.on_open = on_open
sws.on_data = on_data
sws.on_error = on_error

sws.connect()

