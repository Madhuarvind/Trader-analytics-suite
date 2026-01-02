import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set(style="whitegrid")

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# Load datasets
fg_path = BASE / "fear_greed_index.csv"
trader_path = BASE / "historical_trader_data.csv"

print("Loading datasets...")
df_fg = pd.read_csv(fg_path)
df_tr = pd.read_csv(trader_path)

print("Initial rows:")
print(df_fg.head().to_string())
print(df_tr.head().to_string())

# Preprocess Fear/Greed
if 'date' in df_fg.columns:
    df_fg['date'] = pd.to_datetime(df_fg['date']).dt.date
else:
    # fallback: try timestamp
    if 'timestamp' in df_fg.columns:
        df_fg['date'] = pd.to_datetime(df_fg['timestamp'], unit='s').dt.date

# Preprocess trader timestamps
# Prefer 'Timestamp IST' (format: DD-MM-YYYY HH:MM)
if 'Timestamp IST' in df_tr.columns:
    try:
        df_tr['ts'] = pd.to_datetime(df_tr['Timestamp IST'], format="%d-%m-%Y %H:%M")
        # IST -> UTC
        try:
            import pytz
            ist = pytz.timezone('Asia/Kolkata')
            df_tr['ts'] = df_tr['ts'].dt.tz_localize(ist).dt.tz_convert('UTC').dt.tz_localize(None)
        except Exception:
            # If pytz not available, assume local naive times are IST and shift by -5.5h
            df_tr['ts'] = df_tr['ts'] - pd.Timedelta(hours=5, minutes=30)
    except Exception:
        df_tr['ts'] = pd.to_datetime(df_tr['Timestamp IST'], errors='coerce')
elif 'Timestamp' in df_tr.columns:
    # sometimes Timestamp exists with scientific notation — coerce
    df_tr['ts'] = pd.to_datetime(df_tr['Timestamp'], errors='coerce')
else:
    df_tr['ts'] = pd.NaT

# Add date column (UTC date)
df_tr['date'] = df_tr['ts'].dt.date

# Convert Closed PnL to numeric
if 'Closed PnL' in df_tr.columns:
    df_tr['Closed PnL'] = pd.to_numeric(df_tr['Closed PnL'], errors='coerce')
else:
    # try variations
    for col in df_tr.columns:
        if col.lower().replace('_','').replace(' ','') == 'closedpnl':
            df_tr['Closed PnL'] = pd.to_numeric(df_tr[col], errors='coerce')
            break

# Convert Size USD
for col in ['Size USD', 'Size_USD', 'SizeUSD']:
    if col in df_tr.columns:
        df_tr['Size_USD'] = pd.to_numeric(df_tr[col], errors='coerce')
        break

# Quick cleaning: drop rows with no date
df_tr = df_tr[~df_tr['date'].isna()].copy()

# Merge daily sentiment onto trades
# Map sentiment classification per date
sent_map = df_fg.set_index('date')[['classification','value']]

# Join
trades = df_tr.copy()
trades['classification'] = trades['date'].map(lambda d: sent_map.loc[d,'classification'] if d in sent_map.index else np.nan)
trades['sentiment_value'] = trades['date'].map(lambda d: sent_map.loc[d,'value'] if d in sent_map.index else np.nan)

# Trader-level metrics
acct_grp = trades.groupby('Account')
acct_metrics = acct_grp.agg(
    total_trades=('Account','size'),
    win_rate=('Closed PnL', lambda x: (x>0).sum()/x.count() if x.count()>0 else np.nan),
    avg_closedPnL=('Closed PnL', 'mean'),
    median_closedPnL=('Closed PnL','median'),
    avg_trade_usd=('Size_USD','mean')
).reset_index()

acct_metrics.to_csv(OUT / 'account_metrics.csv', index=False)
print(f"Wrote account metrics to {OUT / 'account_metrics.csv'}")

# Daily aggregates
daily = trades.groupby('date').agg(
    trades_count=('Account','size'),
    mean_closedPnL=('Closed PnL','mean'),
    median_closedPnL=('Closed PnL','median'),
    win_rate=('Closed PnL', lambda x: (x>0).sum()/x.count() if x.count()>0 else np.nan),
    mean_size_usd=('Size_USD','mean')
).reset_index()

# merge daily with FG
daily = daily.merge(df_fg[['date','classification','value']], on='date', how='left')

daily.to_csv(OUT / 'daily_metrics.csv', index=False)
print(f"Wrote daily metrics to {OUT / 'daily_metrics.csv'}")

# EDA & Visualizations
plt.figure(figsize=(12,4))
plt.plot(df_fg['date'], df_fg['value'], label='Fear/Greed Value')
plt.title('Fear/Greed Index Over Time')
plt.xlabel('Date')
plt.ylabel('FG Value')
plt.tight_layout()
plt.savefig(OUT/'fg_timeseries.png')
plt.close()

# Boxplot: Closed PnL by sentiment
plt.figure(figsize=(8,6))
sns.boxplot(x='classification', y='Closed PnL', data=trades)
plt.title('Closed PnL by Sentiment Classification')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUT/'closedpnl_by_sentiment_box.png')
plt.close()

# Win rate by sentiment
win_by_sent = trades.groupby('classification').apply(lambda g: (g['Closed PnL']>0).sum()/g['Closed PnL'].count() if g['Closed PnL'].count()>0 else np.nan)
win_by_sent = win_by_sent.reset_index().rename(columns={0:'win_rate'})
win_by_sent.to_csv(OUT/'win_rate_by_sentiment.csv', index=False)

plt.figure(figsize=(8,5))
sns.barplot(x='classification', y='win_rate', data=win_by_sent)
plt.title('Win Rate by Sentiment')
plt.ylim(0,1)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUT/'winrate_by_sentiment.png')
plt.close()

# Statistical test: are Closed PnL distributions different across sentiment groups?
groups = [group['Closed PnL'].dropna().values for name,group in trades.groupby('classification') if group['Closed PnL'].dropna().size>0]

if len(groups) >= 2:
    try:
        h_stat, p_val = stats.kruskal(*groups)
        with open(OUT/'stat_tests.txt','w') as f:
            f.write(f'Kruskal-Wallis H-statistic: {h_stat:.4f}\np-value: {p_val:.4e}\n')
        print('Kruskal-Wallis test saved to outputs/stat_tests.txt')
    except Exception as e:
        print('Stat test failed:', e)

# Save a small summary report
report = {
    'n_trades': int(trades.shape[0]),
    'n_accounts': int(trades['Account'].nunique()),
    'date_range': (str(trades['date'].min()), str(trades['date'].max()))
}
with open(OUT/'summary.txt','w') as f:
    for k,v in report.items():
        f.write(f"{k}: {v}\n")
print('Summary written to outputs/summary.txt')

print('All done. Check the outputs/ folder for CSVs and plots.')
