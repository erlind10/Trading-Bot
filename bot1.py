import os
import time
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from dotenv import load_dotenv
from binance.client import Client
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import ta
import csv
import requests  # Libraria e re për Discord


# LOAD ENV & CONFIG

load_dotenv()
API_KEY = os.getenv("BINANCE_KEY")
API_SECRET = os.getenv("BINANCE_SECRET")
DISCORD_URL = os.getenv("DISCORD_WEBHOOK_URL")

client = Client(API_KEY, API_SECRET, testnet=True)
client.REQUEST_TIMEOUT = 20
symbol = "ETHUSDT"


# DISCORD NOTIFICATION SYSTEM

def send_discord_message(message):
    """Dërgon njoftim në kanalin e Discord via Webhook"""
    if not DISCORD_URL:
        return
    
    payload = {"content": f"🤖 **AI BOT:** {message}"}
    try:
        response = requests.post(DISCORD_URL, json=payload)
        if response.status_code != 204:
            print(f"Discord Error: {response.status_code}")
    except Exception as e:
        print(f"Discord connection error: {e}")


# LOGGING SYSTEM

def log_trade(message):
    with open("trade_logs.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.ctime()}: {message}\n")
    print(message, flush=True)


# UTILS & EXCHANGE RULES

def get_symbol_rules(symbol):
    try:
        info = client.futures_exchange_info()
        for s in info["symbols"]:
            if s["symbol"] == symbol:
                step_size, precision = 0.001, 3
                for f in s["filters"]:
                    if f["filterType"] == "LOT_SIZE":
                        step_size = float(f["stepSize"])
                        precision = len(str(step_size).split(".")[1].rstrip('0')) if step_size < 1 else 0
                return step_size, precision
    except Exception as e:
        log_trade(f"Error getting rules: {e}")
    return 0.001, 3

def get_data():
    try:
        klines = client.futures_klines(symbol=symbol, interval="15m", limit=1000)
        df = pd.DataFrame(klines)
        df["close"] = df[4].astype(float)
        df["high"] = df[2].astype(float)
        df["low"] = df[3].astype(float)
        df["volume"] = df[5].astype(float)

        df["rsi"] = ta.momentum.RSIIndicator(df["close"]).rsi() / 100.0
        adx_i = ta.trend.ADXIndicator(df["high"], df["low"], df["close"])
        df["adx"] = adx_i.adx() / 100.0
        atr_i = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"])
        df["atr_pct"] = atr_i.average_true_range() / df["close"]
        bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
        df["bb_upper_dist"] = (bb.bollinger_hband() - df["close"]) / df["close"]
        df["bb_lower_dist"] = (df["close"] - bb.bollinger_lband()) / df["close"]
        df["vol_ratio"] = df["volume"] / df["volume"].rolling(window=20).mean()

        df.dropna(inplace=True)
        return df
    except Exception as e:
        log_trade(f"Error fetching data: {e}")
        return None

def has_position():
    try:
        pos = client.futures_position_information(symbol=symbol)
        for p in pos:
            if abs(float(p["positionAmt"])) > 0.0001:
                return True, float(p["positionAmt"]), float(p["entryPrice"])
        return False, 0, 0
    except:
        return False, 0, 0


# TRADING ENVIRONMENT

class TradingEnv(gym.Env):
    def __init__(self, df):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.current_step = 0
        self.position = 0 
        self.entry_price = 0
        self.action_space = spaces.Discrete(3) 
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        return self._get_obs(), {}

    def _get_obs(self):
        row = self.df.iloc[self.current_step]
        return np.array([
            row["rsi"], row["adx"], row["atr_pct"], 
            row["bb_upper_dist"], row["bb_lower_dist"], row["vol_ratio"]
        ], dtype=np.float32)

    def step(self, action):
        current_price = self.df.iloc[self.current_step]["close"]
        reward = 0
        
        if self.position == 1:
            prev_price = self.df.iloc[self.current_step - 1]["close"]
            reward = (current_price - prev_price) / prev_price
        elif self.position == 2:
            prev_price = self.df.iloc[self.current_step - 1]["close"]
            reward = (prev_price - current_price) / prev_price

        if action == 1 and self.position == 0:
            self.position = 1
            self.entry_price = current_price
        elif action == 2 and self.position == 0:
            self.position = 2
            self.entry_price = current_price
        elif action == 0 and self.position != 0:
            self.position = 0
            self.entry_price = 0

        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        return self._get_obs(), reward, done, False, {}


# EXECUTION LOGIC

def calculate_qty(target_usdt, price):
    step, precision = get_symbol_rules(symbol)
    qty = round((target_usdt / price), precision)
    if (qty * price) < 5.1: # Binance Futures minimum është zakonisht 5 USDT
        qty = round((6 / price), precision)
    return qty

def save_trade_history(symbol, side, price, qty, sl, tp):
    file_name = "history_trades.csv"
    headers = ["Timestamp", "Symbol", "Side", "Entry_Price", "Qty", "Stop_Loss", "Take_Profit"]
    data = [time.ctime(), symbol, side, price, qty, sl, tp]
    file_exists = os.path.isfile(file_name)
    with open(file_name, "a", newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(data)

def execute_trade(action, qty, price):
    try:


        client.futures_cancel_all_open_orders(symbol=symbol)



        client.futures_change_leverage(symbol=symbol, leverage=10)
        try:
            client.futures_change_margin_type(symbol=symbol, marginType="ISOLATED")
        except: pass

        if action == 1: # BUY
            side, close_side = "BUY", "SELL"
            sl, tp = price * 0.985, price * 1.03
        elif action == 2: # SELL
            side, close_side = "SELL", "BUY"
            sl, tp = price * 1.015, price * 0.97
        else: return

        log_trade(f">>> EXECUTING {side} | Qty: {qty} | Price: {price}")
        
        # Ekzekutimi i urdhrave
        client.futures_create_order(symbol=symbol, side=side, type="MARKET", quantity=qty)
        client.futures_create_order(symbol=symbol, side=close_side, type="STOP_MARKET", stopPrice=round(sl, 1), closePosition=True)
        client.futures_create_order(symbol=symbol, side=close_side, type="TAKE_PROFIT_MARKET", stopPrice=round(tp, 1), closePosition=True)
        
        save_trade_history(symbol, side, price, qty, round(sl, 1), round(tp, 1))
        
        # NJOFTIMI NE DISCORD (HAPJA)
        msg = (f"🚀 **POZICION I RI HAPUR!**\n"
               f"**Symbol:** {symbol}\n"
               f"**Side:** {side}\n"
               f"**Price:** {price}\n"
               f"**Qty:** {qty}\n"
               f"**SL:** {round(sl, 1)} | **TP:** {round(tp, 1)}")
        send_discord_message(msg)

    except Exception as e:
        log_trade(f"!!! Trade Error: {e}")
        send_discord_message(f"❌ Gabim gjatë ekzekutimit: {e}")


# MAIN BOT LOOP

def run_bot():
    start_msg = "🟢 Boti i Tregtimit u aktivizua dhe po monitoron tregun..."
    log_trade(start_msg)
    send_discord_message(start_msg)

    model_path = "ppo_trading_model_v2.zip"
    trade_value_usdt = 100 
    
    df = get_data()
    if df is None: return

    env = DummyVecEnv([lambda: TradingEnv(df)])

    if os.path.exists(model_path):
        model = PPO.load(model_path, env=env)
    else:
        log_trade("Trajnimi fillestar...")
        model = PPO("MlpPolicy", env, verbose=0)
        model.learn(total_timesteps=15000) 
        model.save(model_path)

    last_retrain = time.time()
    was_in_position = False # Përdoret për të parë kur mbyllet një trade

    while True:
        try:
            in_pos, amt, entry_price = has_position()
            
            # Detektimi i mbylljes së pozicionit (kur ishte True dhe bëhet False)
            if was_in_position and not in_pos:
                close_msg = f"🏁 **POZICIONI U MBYLL!** (SL, TP ose Manualisht)"
                log_trade(close_msg)
                send_discord_message(close_msg)
            
            was_in_position = in_pos

            if in_pos:
                time.sleep(30)
                continue

            df = get_data()
            if df is None: 
                time.sleep(10)
                continue
            
            last = df.iloc[-1]
            obs = np.array([
                last["rsi"], last["adx"], last["atr_pct"], 
                last["bb_upper_dist"], last["bb_lower_dist"], last["vol_ratio"]
            ], dtype=np.float32)

            action, _ = model.predict(obs, deterministic=True)
            
            if action != 0:
                qty = calculate_qty(trade_value_usdt, last["close"])
                execute_trade(action, qty, last["close"])
            
            if time.time() - last_retrain > 7200:
                log_trade("Ritrajnim i lehtë...")
                model.learn(total_timesteps=3000)
                model.save(model_path)
                last_retrain = time.time()

            time.sleep(60)

        except Exception as e:
            log_trade(f"LOOP ERROR: {e}")
            time.sleep(10)

if __name__ == "__main__":
    run_bot()
