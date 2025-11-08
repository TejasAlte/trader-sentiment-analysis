import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path('data')
PLOT_DIR = Path('plots')
PLOT_DIR.mkdir(exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
SENTIMENT_COLORS = {
    'Extreme Fear': '#d62728',
    'Fear': '#ff7f0e',
    'Neutral': '#7f7f7f',
    'Greed': '#2ca02c',
    'Extreme Greed': '#1f77b4'
}

def load_data():
    print("Loading merged data...")
    data_path = DATA_DIR / 'historical_trades_with_sentiment.csv'
    df = pd.read_csv(data_path, parse_dates=['Timestamp IST'])
    df = df.dropna(subset=['classification'])
    print(f"Loaded {len(df)} records")
    return df

def plot_mean_pnl_by_sentiment(df):
    print("Creating: Mean PnL by Sentiment...")
    mean_pnl = df.groupby('classification')['Closed PnL'].mean().reindex(SENTIMENT_ORDER)
    
    plt.figure(figsize=(10, 6))
    colors = [SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]
    bars = plt.bar(mean_pnl.index, mean_pnl.values, color=colors, edgecolor='black', linewidth=1.2)
    
    plt.xlabel('Market Sentiment', fontsize=12, fontweight='bold')
    plt.ylabel('Mean Closed PnL', fontsize=12, fontweight='bold')
    plt.title('Average Trader Performance by Market Sentiment', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'mean_pnl_by_sentiment.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_pnl_distribution(df):
    print("Creating: PnL Distribution Boxplot...")
    plt.figure(figsize=(12, 7))
    sns.boxplot(data=df, x='classification', y='Closed PnL', 
                order=SENTIMENT_ORDER, palette=SENTIMENT_COLORS)
    
    plt.xlabel('Market Sentiment', fontsize=12, fontweight='bold')
    plt.ylabel('Closed PnL', fontsize=12, fontweight='bold')
    plt.title('Distribution of Closed PnL', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    
    q1, q99 = df['Closed PnL'].quantile([0.01, 0.99])
    plt.ylim(q1, q99)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'pnl_distribution_boxplot.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_trade_volume(df):
    print("Creating: Trade Volume by Sentiment...")
    sentiment_counts = df['classification'].value_counts().reindex(SENTIMENT_ORDER)
    
    plt.figure(figsize=(10, 6))
    colors = [SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]
    bars = plt.bar(sentiment_counts.index, sentiment_counts.values, 
                   color=colors, edgecolor='black', linewidth=1.2)
    
    plt.xlabel('Market Sentiment', fontsize=12, fontweight='bold')
    plt.ylabel('Number of Trades', fontsize=12, fontweight='bold')
    plt.title('Trading Volume by Market Sentiment', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height):,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'trade_count_by_sentiment.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("="*60)
    print("Generating Visualizations")
    print("="*60)
    
    df = load_data()
    plot_mean_pnl_by_sentiment(df)
    plot_pnl_distribution(df)
    plot_trade_volume(df)
    
    print("="*60)
    print(f"All visualizations saved to {PLOT_DIR}/")
    print("="*60)

if __name__ == "__main__":
    main()
