import yfinance as yf
import os

ticker_symbol = "RELIANCE.NS"

def data_download(ticker_symbol, filename=None):
    ticker = yf.Ticker(ticker_symbol)
    data = ticker.history(period="5y")
    data = data.drop(columns=["Stock Splits"], errors="ignore")

    if not filename:
        filename = ticker_symbol.replace(".", "_") + ".csv"

    os.makedirs("data", exist_ok=True)  # ensure folder exists
    filepath = os.path.join("data", filename)
    data.to_csv(filepath)

    print("Data has been successfully saved at", filepath)

data_download(ticker_symbol)
