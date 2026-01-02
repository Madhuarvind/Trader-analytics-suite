import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]
OUTPUT_DIR = 'images'

def load_data():
    try:
        df_trader = pd.read_csv('historical_trader_data.csv', header=None)
        # Using known column map
        trader_cols = [
            'account', 'symbol', 'execution_price', 'size', 'value', 'side', 
            'time_str', 'start_position', 'event', 'closed_pnl', 'tx_hash', 
            'col11', 'col12', 'leverage_raw', 'col14', 'timestamp_ms'
        ]
        df_trader.columns = trader_cols
        return df_trader
    except Exception as e:
        print(f"Error: {e}")
        return None

def advanced_analysis(df_trader):
    print("Pre-processing for Advanced Analysis...")
    # Fix numeric
    for c in ['closed_pnl', 'value', 'leverage_raw', 'size']:
        df_trader[c] = pd.to_numeric(df_trader[c], errors='coerce').fillna(0)
        
    # 1. Sparsity Check
    df_trader['timestamp'] = pd.to_datetime(df_trader['timestamp_ms'], unit='ms', errors='coerce')
    # Fallback
    mask_nat = df_trader['timestamp'].isna()
    if mask_nat.any():
        df_trader.loc[mask_nat, 'timestamp'] = pd.to_datetime(
            df_trader.loc[mask_nat, 'time_str'], dayfirst=True, errors='coerce'
        )
    
    unique_days = df_trader['timestamp'].dt.date.nunique()
    print(f"Unique Trading Days: {unique_days}")
    print(df_trader['timestamp'].dt.date.value_counts().head(10))

    # 2. Trader Profiling
    print("\nProfiling Traders...")
    trader_profile = df_trader.groupby('account').agg({
        'closed_pnl': ['sum', 'mean', 'std', 'count'],
        'value': 'sum',
        'leverage_raw': 'mean'
    })
    trader_profile.columns = ['total_pnl', 'avg_pnl', 'pnl_std', 'trade_count', 'total_volume', 'avg_leverage']
    
    # Calculate Win Rate
    # Assuming PnL > 0 is a win
    wins = df_trader[df_trader['closed_pnl'] > 0].groupby('account').size()
    trader_profile['wins'] = wins
    trader_profile['wins'] = trader_profile['wins'].fillna(0)
    trader_profile['win_rate'] = trader_profile['wins'] / trader_profile['trade_count']
    
    # Filter for active traders (e.g. > 5 trades) for meaningful clustering
    active_traders = trader_profile[trader_profile['trade_count'] > 5].copy()
    print(f"Active Traders (>5 trades): {len(active_traders)}")
    
    # 3. K-Means Clustering
    print("\nRunning K-Means Clustering...")
    features = ['total_pnl', 'trade_count', 'total_volume', 'avg_leverage', 'win_rate']
    X = active_traders[features].fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=4, random_state=42)
    active_traders['cluster'] = kmeans.fit_predict(X_scaled)
    
    print("\nCluster Centers (mean values):")
    print(active_traders.groupby('cluster')[features].mean())
    
    # Visualize Clusters
    plt.figure()
    sns.scatterplot(data=active_traders, x='total_volume', y='total_pnl', hue='cluster', palette='viridis', alpha=0.7)
    plt.title('Trader Clusters: Volume vs PnL')
    plt.xscale('log') 
    # Symlog for PnL allows negative values on log-like scale
    plt.yscale('symlog')
    plt.savefig(f'{OUTPUT_DIR}/trader_clusters.png')
    
    # Win Rate Distribution
    plt.figure()
    sns.histplot(active_traders['win_rate'], bins=20, kde=True)
    plt.title('Distribution of Trader Win Rates')
    plt.savefig(f'{OUTPUT_DIR}/win_rate_dist.png')

    return active_traders

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        profiles = advanced_analysis(df)
        with open('advanced_stats.txt', 'w') as f:
            f.write(profiles.groupby('cluster')[['total_pnl', 'trade_count', 'win_rate']].mean().to_string())
