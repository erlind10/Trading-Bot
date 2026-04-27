This is a reinforcement learning-based trading bot for Binance Futures. It uses the **PPO (Proximal Policy Optimization)** algorithm to trade ETH/USDT. The bot doesn't just follow static rules; it learns from market volatility and technical indicators to decide when to go Long, Short, or stay flat.

 What's inside?
RL Engine:** Powered by `stable-baselines3` (PPO).
Indicators:** Uses RSI, ADX, ATR, and Bollinger Bands for market state representation.
Risk Management:** Auto-calculates lot sizes and sets hard Stop-Loss/Take-Profit orders on Binance.
Live Alerts:** Sends trade execution details and PnL updates to Discord.
Self-Updating:** Retrains the model periodically to keep up with shifting market trends.

Quick Start

1. Setup Environment
Rename `.env.example` to `.env` and add your keys:
```bash
BINANCE_KEY=your_key
BINANCE_SECRET=your_secret
DISCORD_WEBHOOK_URL=your_url
