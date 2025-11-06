# Person 2: Data Science & Procurement
# This module is responsible for fetching and processing financial data.
# --- THIS IS THE CORRECTED VERSION ---

import yfinance as yf
import pandas as pd
import numpy as np

def fetch_data(tickers, start_date, end_date):
    """
    Fetches stock data from Yahoo Finance and calculates log returns.
    
    Parameters:
    - tickers (list): List of stock ticker symbols.
    - start_date (str): Start date 'YYYY-MM-DD'.
    - end_date (str): End date 'YYYY-MM-DD'.
    
    Returns:
    - pd.DataFrame: Daily log returns of the assets.
    - pd.DataFrame: Raw closing prices of the assets.
    """
    try:
        # --- FIX ---
        # Explicitly set auto_adjust=True (the new default)
        # This means we must use the 'Close' column, as 'Adj Close' will not exist.
        data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)
        
        if data.empty:
            print("Error: No data fetched. Check tickers and date range.")
            return None, None
            
        # Handle single ticker download (yfinance column structure differs)
        if len(tickers) == 1:
            # --- FIX ---
            # Changed 'Adj Close' to 'Close'
            prices = data[['Close']].copy()
            prices.columns = tickers
        else:
            # --- FIX ---
            # Changed 'Adj Close' to 'Close'
            prices = data['Close'].copy()

        # Drop any rows with NaN values (e.g., market holidays)
        prices = prices.dropna()
        
        # Calculate daily log returns
        log_returns = np.log(prices / prices.shift(1)).dropna()
        
        return log_returns, prices

    except Exception as e:
        print(f"Error fetching data: {e}")
        return None, None

if __name__ == "__main__":
    # Example usage for testing
    test_tickers = ['AAPL', 'GOOG']
    test_start = '2020-01-01'
    test_end = '2023-12-31'
    
    log_returns, prices = fetch_data(test_tickers, test_start, test_end)
    
    if log_returns is not None:
        print("--- Log Returns (Head) ---")
        print(log_returns.head())
        print("\n--- Price Data (Head) ---")
        print(prices.head())