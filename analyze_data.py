import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]

# Output directory for images
OUTPUT_DIR = 'images'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data():
    print("Loading data...")
    try:
        # Load Sentiment Data
        df_sentiment = pd.read_csv('fear_greed_index.csv')
        df_sentiment.columns = [c.lower().strip() for c in df_sentiment.columns]
        
        # Load Trader Data
        trader_cols = [
            'account', 'symbol', 'execution_price', 'size', 'value', 'side', 
            'time_str', 'start_position', 'event', 'closed_pnl', 'tx_hash', 
            'col11', 'col12', 'leverage_raw', 'col14', 'timestamp_ms'
        ]
        df_trader = pd.read_csv('historical_trader_data.csv', header=None, names=trader_cols)
        
        return df_sentiment, df_trader
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def process_data(df_sentiment, df_trader):
    print("Processing data...")
    
    # --- Process Sentiment ---
    # Prioritize 'date' column if it exists and looks like a date string
    if 'date' in df_sentiment.columns:
        df_sentiment['date'] = pd.to_datetime(df_sentiment['date'], errors='coerce').dt.date
    elif 'timestamp' in df_sentiment.columns:
        # Fallback to timestamp (seconds)
        df_sentiment['date'] = pd.to_datetime(df_sentiment['timestamp'], unit='s', errors='coerce').dt.date
    else:
        print("Warning: Could not find date column in sentiment data")

    # Rename value column for clarity
    val_col = next((col for col in df_sentiment.columns if 'val' in col or 'fng' in col), None)
    if val_col:
        df_sentiment = df_sentiment.rename(columns={val_col: 'fng_value'})
    
    # --- Process Trader Data ---
    # Use timestamp_ms (index 15 in original CSV)
    df_trader['timestamp'] = pd.to_datetime(df_trader['timestamp_ms'], unit='ms', errors='coerce')
    
    # Fallback/Repair NaTs
    mask_nat = df_trader['timestamp'].isna()
    if mask_nat.any():
        df_trader.loc[mask_nat, 'timestamp'] = pd.to_datetime(
            df_trader.loc[mask_nat, 'time_str'], dayfirst=True, errors='coerce'
        )
        
    df_trader['date'] = df_trader['timestamp'].dt.date
    
    # Clean Numeric Columns
    numeric_cols = ['closed_pnl', 'size', 'value', 'execution_price', 'leverage_raw']
    for col in numeric_cols:
        df_trader[col] = pd.to_numeric(df_trader[col], errors='coerce').fillna(0)

    df_trader = df_trader.dropna(subset=['date'])
    
    return df_sentiment, df_trader

def analyze_and_plot(df_sentiment, df_trader):
    print("Analyzing and Plotting...")
    
    # Merge Datasets
    daily_trader = df_trader.groupby('date').agg({
        'closed_pnl': ['sum', 'mean', 'count'],
        'value': 'sum',
        'account': 'nunique'
    }).reset_index()
    
    daily_trader.columns = ['date', 'total_pnl', 'avg_pnl', 'trade_count', 'total_volume', 'active_traders']
    
    # Inner Merge
    merged_df = pd.merge(daily_trader, df_sentiment, on='date', how='inner')
    
    print(f"Merged Data Points: {len(merged_df)}")
    
    if len(merged_df) > 0:
        # --- Plot 1: Sentiment vs Total PnL ---
        fig, ax1 = plt.subplots()
        color = 'tab:red'
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Total Daily PnL', color=color)
        ax1.plot(merged_df['date'], merged_df['total_pnl'], color=color, alpha=0.6, label='Total PnL')
        ax1.tick_params(axis='y', labelcolor=color)
        
        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel('Fear/Greed Index', color=color)
        if 'fng_value' in merged_df.columns:
            ax2.plot(merged_df['date'], merged_df['fng_value'], color=color, alpha=0.6, label='F&G Index')
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title('Daily Trader PnL vs Fear/Greed Index')
        fig.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/pnl_vs_sentiment.png')
        plt.close()

        # --- Plot 2: Scatter Plot ---
        if 'fng_value' in merged_df.columns:
            plt.figure()
            sns.scatterplot(data=merged_df, x='fng_value', y='total_pnl')
            plt.title('Correlation: Sentiment vs Daily PnL')
            plt.savefig(f'{OUTPUT_DIR}/correlation_scatter.png')
            plt.close()

        # --- Plot 3: Leverage vs PnL or Sentiment ---
        # Need to merge back to raw trader data to see leverage vs sentiment per trade?
        # That's expensive. Let's stick to daily aggregate leverage?
        # Or just distribution of leverage (already have it)
        plt.figure()
        sns.histplot(df_trader['leverage_raw'].clip(upper=100), bins=50)
        plt.title('Distribution of Leverage')
        plt.savefig(f'{OUTPUT_DIR}/leverage_dist.png')
        plt.close()

    return merged_df

if __name__ == "__main__":
    df_s, df_t = load_data()
    if df_s is not None and df_t is not None:
        df_s, df_t = process_data(df_s, df_t)
        merged = analyze_and_plot(df_s, df_t)
        
        with open('summary_stats.txt', 'w') as f:
            f.write("Analysis Complete.\n")
            if merged is not None and 'fng_value' in merged.columns and len(merged) > 1:
                corr = merged['fng_value'].corr(merged['total_pnl'])
                f.write(f"Correlation (Sentiment vs PnL): {corr}\n")
                f.write(f"Merged Days: {len(merged)}\n")
            f.write(f"Total Trades Analyzed: {len(df_t)}\n")
