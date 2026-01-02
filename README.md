# Trading Sentiment Analysis

A comprehensive data analytics project that analyzes trading performance in correlation with market sentiment (Fear & Greed Index). This project explores the relationship between trader behavior and sentiment indicators to provide insights into trading patterns and performance metrics.

## Overview

This repository contains Python-based analysis tools that process historical trader data alongside the Fear & Greed Index to uncover correlations between market sentiment and trading outcomes. The analysis includes statistical testing, performance profiling, and visualization of trading metrics.

## Features

- **Sentiment-Performance Correlation**: Analyze how Fear & Greed Index values correlate with trader profitability and win rates
- **Trader Profiling**: Comprehensive profiling of trading accounts including PnL statistics, leverage analysis, and performance metrics
- **Statistical Analysis**: Advanced statistical tests (T-tests, correlation analysis) to validate trading patterns
- **Data Visualization**: Interactive charts and plots for intuitive understanding of trading trends
- **Time Series Analysis**: Track sentiment and trading metrics over time with temporal analysis
- **Account Metrics**: Generate detailed account-level performance reports

## Project Structure

```
├── analysis.py                    # Main sentiment-trader correlation analysis
├── analyze_data.py               # Data loading and processing pipeline
├── advanced_analysis.py           # Advanced trader profiling and clustering
├── fear_greed_index.csv          # Sentiment/Fear-Greed Index data
├── historical_trader_data.csv    # Trading transaction history
├── outputs/                       # Generated reports and metrics
│   ├── account_metrics.csv       # Account-level statistics
│   ├── daily_metrics.csv         # Daily aggregated metrics
│   ├── win_rate_by_sentiment.csv # Win rates segmented by sentiment
│   └── summary.txt               # Statistical summary report
└── images/                        # Generated visualizations
    ├── fg_timeseries.png         # Fear/Greed Index time series
    ├── winrate_by_sentiment.png  # Win rate by sentiment bins
    └── closedpnl_by_sentiment_box.png  # PnL distribution plots
```

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy
- pytz (optional, for timezone handling)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/trading-sentiment-analysis.git
cd trading-sentiment-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Main Analysis
```bash
python analysis.py
```

This script:
- Loads and preprocesses trader and sentiment data
- Merges data by date
- Performs sentiment-based analysis
- Generates account metrics and statistical tests
- Creates visualizations

### Run Advanced Analysis
```bash
python advanced_analysis.py
```

This script provides:
- Trader profiling with clustering
- Advanced metrics computation
- Leverage and trading pattern analysis
- Detailed statistics on trading behavior

### Run Data Analysis
```bash
python analyze_data.py
```

Generates comprehensive data analysis with focus on sentiment-performance relationships.

## Key Outputs

### Reports
- **account_metrics.csv**: Account ID, total PnL, win rate, trade count, average leverage
- **daily_metrics.csv**: Daily sentiment values, trading metrics, and performance indicators
- **win_rate_by_sentiment.csv**: Win rates grouped by sentiment categories (extreme fear, fear, neutral, greed, extreme greed)
- **summary.txt**: Statistical test results and correlation analysis

### Visualizations
- **fg_timeseries.png**: Fear & Greed Index evolution over time
- **winrate_by_sentiment.png**: Win rate distribution across sentiment bins
- **closedpnl_by_sentiment_box.png**: Profitability box plots by sentiment level

## Analysis Highlights

This project examines:
1. **Correlation Analysis**: Pearson/Spearman correlations between sentiment and trading metrics
2. **Performance Segmentation**: How traders perform across different sentiment regimes
3. **Statistical Validation**: T-tests and ANOVA to validate performance differences
4. **Temporal Patterns**: Trading behavior trends over time
5. **Risk Metrics**: Leverage analysis and drawdown patterns by sentiment

## Data Preprocessing

The project handles:
- Multiple timestamp formats (IST to UTC conversion)
- Missing and malformed data with fallback strategies
- Date standardization across datasets
- Outlier detection and handling
- Null value imputation

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or suggestions, please open an issue in the repository.
