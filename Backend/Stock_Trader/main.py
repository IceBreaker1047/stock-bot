from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import os
import yfinance as yf
from bot_sim import evolve

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

live_stats = {
    "latestGeneration": 0,
    "generations": []
}

def download_stock_csv(symbol: str):
    os.makedirs("data", exist_ok=True)
    filename = f"{symbol.replace('.', '_')}.csv"
    filepath = os.path.join("data", filename)
    if os.path.exists(filepath):
        return filepath
    ticker = yf.Ticker(symbol)
    data = ticker.history(period="5y")
    data = data.drop(columns=["Stock Splits"])
    data.to_csv(filepath)
    return filepath

def run_training(symbol: str):
    filepath = download_stock_csv(symbol)
    df = pd.read_csv(filepath)
    df = df.sort_index().dropna()

    live_stats["latestGeneration"] = 0
    live_stats["generations"] = []

    def update_live_stats(gen, best_val):
        live_stats["latestGeneration"] = gen
        live_stats["generations"].append({"generation": gen, "bestFitness": best_val})
        print(f"Stock: {symbol} | Generation: {gen} | Best Fitness: {best_val}")

    best_bot, history = evolve(df, callback=update_live_stats)
    print(f"Training completed for {symbol}")


@app.post("/api/train")
async def train_stock(stock: dict, background_tasks: BackgroundTasks):
    symbol = stock.get("symbol")
    if not symbol:
        return {"error": "No symbol provided"}
    background_tasks.add_task(run_training, symbol)
    return {"message": f"Training started for {symbol}"}

@app.get("/api/stats")
async def get_stats():
    return live_stats
