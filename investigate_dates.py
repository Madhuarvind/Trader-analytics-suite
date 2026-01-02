import pandas as pd
import matplotlib.pyplot as plt

def investigate():
    print("Loading data...")
    df_s = pd.read_csv('fear_greed_index.csv')
    df_s.columns = [c.lower().strip() for c in df_s.columns]
    
    # Clean Sentinment Dates
    if 'date' in df_s.columns:
        df_s['dt'] = pd.to_datetime(df_s['date'], errors='coerce')
    elif 'timestamp' in df_s.columns:
        df_s['dt'] = pd.to_datetime(df_s['timestamp'], unit='s', errors='coerce')
        
    print(f"Sentiment Dates: {df_s['dt'].min()} to {df_s['dt'].max()}")
    print(f"Sentiment Count: {len(df_s)}")
    
    # Clean Trader Dates
    df_t = pd.read_csv('historical_trader_data.csv', header=None)
    # Col 15 is timestamp_ms
    timestamps = pd.to_numeric(df_t[15], errors='coerce')
    df_t['dt'] = pd.to_datetime(timestamps, unit='ms', errors='coerce')
    
    print(f"Trader Dates: {df_t['dt'].min()} to {df_t['dt'].max()}")
    print(f"Trader Count: {len(df_t)}")
    
    # Check overlap
    s_dates = set(df_s['dt'].dt.date.dropna())
    t_dates = set(df_t['dt'].dt.date.dropna())
    
    overlap = s_dates.intersection(t_dates)
    print(f"Overlapping Days: {len(overlap)}")
    
    # Histogram
    plt.figure(figsize=(10,6))
    plt.hist(df_s['dt'].dropna(), bins=50, alpha=0.5, label='Sentiment')
    plt.hist(df_t['dt'].dropna(), bins=50, alpha=0.5, label='Trader')
    plt.legend()
    plt.title('Date Distribution')
    plt.savefig('date_dist_debug.png')
    
    # Print sample of trader dates
    print("Sample Trader Dates:")
    print(df_t['dt'].dropna().sample(10))

if __name__ == "__main__":
    investigate()
