import pandas as pd
import sys

# Redirect stdout to a file for safe reading
sys.stdout = open('dates_debug.log', 'w', encoding='utf-8')

try:
    print("Loading datasets for range check...")
    df_s = pd.read_csv('fear_greed_index.csv')
    df_t = pd.read_csv('historical_trader_data.csv', header=None)

    col0 = df_s.columns[0]
    df_s['date'] = pd.to_datetime(df_s[col0], dayfirst=True, errors='coerce')
    print("\nSentiment Data Date Range:")
    print(f"{df_s['date'].min()} to {df_s['date'].max()}")
    print("Sample dates:", df_s['date'].head().tolist())

    timestamps = pd.to_numeric(df_t[15], errors='coerce')
    dates_from_ms = pd.to_datetime(timestamps, unit='ms', errors='coerce')
    print("\nTrader Data Date Range (from ms timestamp):")
    print(f"{dates_from_ms.min()} to {dates_from_ms.max()}")

    dates_from_str = pd.to_datetime(df_t[6], dayfirst=True, errors='coerce')
    print("\nTrader Data Date Range (from string):")
    print(f"{dates_from_str.min()} to {dates_from_str.max()}")

except Exception as e:
    print(e)
