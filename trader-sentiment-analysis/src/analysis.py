import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

CHUNK_SIZE = 50000
DATA_DIR = Path('data')
OUTPUT_DIR = Path('data')

def load_sentiment_data(filepath):
    print("Loading sentiment data...")
    sentiment_df = pd.read_csv(filepath)
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.date
    sentiment_df = sentiment_df[['date', 'classification', 'value']]
    print(f"Loaded {len(sentiment_df)} sentiment records")
    return sentiment_df

def process_trader_data_chunked(filepath, sentiment_df):
    print("Processing trader data in chunks...")
    results = []
    chunk_count = 0
    
    use_cols = [
        'Account', 'Coin', 'Execution Price', 'Size Tokens', 'Size USD',
        'Side', 'Timestamp IST', 'Closed PnL', 'Fee'
    ]
    
    for chunk in pd.read_csv(filepath, chunksize=CHUNK_SIZE, usecols=use_cols):
        chunk_count += 1
        chunk['Timestamp IST'] = pd.to_datetime(chunk['Timestamp IST'], 
                                                  format='%d-%m-%Y %H:%M', 
                                                  errors='coerce')
        chunk['date'] = chunk['Timestamp IST'].dt.date
        merged = chunk.merge(sentiment_df, on='date', how='left')
        results.append(merged)
        print(f"  Processed chunk {chunk_count} ({len(chunk)} rows)")
    
    print("Combining all chunks...")
    full_merged = pd.concat(results, ignore_index=True)
    print(f"Total records after merge: {len(full_merged)}")
    return full_merged

def calculate_summary_statistics(df):
    print("Calculating summary statistics...")
    df_clean = df.dropna(subset=['classification'])
    summaries = {}
    
    summaries['mean_pnl'] = df_clean.groupby('classification')['Closed PnL'].agg([
        'mean', 'median', 'std', 'count'
    ]).round(2)
    
    summaries['trade_sides'] = df_clean.groupby(['classification', 'Side']).size().unstack(fill_value=0)
    summaries['volume_usd'] = df_clean.groupby('classification')['Size USD'].sum().round(2)
    summaries['fees'] = df_clean.groupby('classification')['Fee'].sum().round(2)
    
    return summaries

def save_results(merged_df, summaries):
    print("Saving results...")
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    output_path = OUTPUT_DIR / 'historical_trades_with_sentiment.csv'
    merged_df.to_csv(output_path, index=False)
    print(f"  Saved merged data to {output_path}")
    
    for name, df in summaries.items():
        summary_path = OUTPUT_DIR / f'summary_{name}.csv'
        df.to_csv(summary_path)
        print(f"  Saved {name} to {summary_path}")

def main():
    print("="*60)
    print("Bitcoin Trader Performance vs Market Sentiment Analysis")
    print("="*60)
    
    sentiment_file = DATA_DIR / 'fear_greed_index.csv'
    trader_file = DATA_DIR / 'historical_data.csv'
    
    if not sentiment_file.exists():
        raise FileNotFoundError(f"Sentiment file not found: {sentiment_file}")
    if not trader_file.exists():
        raise FileNotFoundError(f"Trader data file not found: {trader_file}")
    
    sentiment_df = load_sentiment_data(sentiment_file)
    merged_df = process_trader_data_chunked(trader_file, sentiment_df)
    summaries = calculate_summary_statistics(merged_df)
    
    print("Key Findings:")
    print(summaries['mean_pnl'])
    print(summaries['trade_sides'])
    
    save_results(merged_df, summaries)
    print("="*60)
    print("Analysis complete!")
    print("="*60)

if __name__ == "__main__":
    main()
