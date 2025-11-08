import pandas as pd
import numpy as np

def clean_numeric_column(series, fill_value=0):
    return pd.to_numeric(series, errors='coerce').fillna(fill_value)

def calculate_profit_ratio(df):
    profitable = df[df['Closed PnL'] > 0]
    unprofitable = df[df['Closed PnL'] <= 0]
    
    metrics = {
        'total_trades': len(df),
        'profitable_trades': len(profitable),
        'unprofitable_trades': len(unprofitable),
        'win_rate': len(profitable) / len(df) * 100 if len(df) > 0 else 0,
        'avg_profit': profitable['Closed PnL'].mean() if len(profitable) > 0 else 0,
        'avg_loss': unprofitable['Closed PnL'].mean() if len(unprofitable) > 0 else 0
    }
    
    return pd.Series(metrics)

def format_currency(value):
    return f"Dollar{value:,.2f}"

def format_percentage(value):
    return f"{value:.2f}%"
