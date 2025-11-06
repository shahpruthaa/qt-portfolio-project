# Person 4: Quantitative Analyst (Optimization)
# This module contains the core Markowitz portfolio optimization logic.

import numpy as np
from scipy.optimize import minimize

def optimize_portfolio(log_returns):
    """
    Finds the optimal portfolio (max Sharpe Ratio) using scipy.optimize.
    
    Parameters:
    - log_returns (pd.DataFrame): Historical daily log returns.
    
    Returns:
    - dict: A dictionary containing optimal weights, return, volatility, and Sharpe ratio.
    """
    
    # Basic portfolio parameters
    num_assets = len(log_returns.columns)
    annual_returns = log_returns.mean() * 252
    annual_cov = log_returns.cov() * 252
    
    # Risk-free rate (e.g., 2% for T-bill)
    risk_free_rate = 0.02

    def get_portfolio_stats(weights):
        """Helper function to calculate portfolio stats."""
        weights = np.array(weights)
        port_return = np.sum(annual_returns * weights)
        port_volatility = np.sqrt(np.dot(weights.T, np.dot(annual_cov, weights)))
        sharpe_ratio = (port_return - risk_free_rate) / port_volatility
        return port_return, port_volatility, sharpe_ratio

    def negative_sharpe(weights):
        """Objective function to minimize (negative Sharpe Ratio)."""
        return -get_portfolio_stats(weights)[2]

    # Constraints (weights sum to 1)
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    
    # Bounds (each weight is between 0 and 1, no shorting)
    bounds = tuple((0, 1) for _ in range(num_assets))
    
    # Initial guess (equal weights)
    initial_weights = np.array([1./num_assets] * num_assets)

    # Run the optimization
    try:
        opt_results = minimize(negative_sharpe,
                               initial_weights,
                               method='SLSQP',
                               bounds=bounds,
                               constraints=constraints)
    
        if not opt_results.success:
            print("Optimization failed.")
            return None

        optimal_weights = opt_results.x
        optimal_return, optimal_vol, optimal_sharpe = get_portfolio_stats(optimal_weights)

        results = {
            "tickers": log_returns.columns.tolist(),
            "weights": optimal_weights,
            "return": optimal_return,
            "volatility": optimal_vol,
            "sharpe_ratio": optimal_sharpe
        }
        return results

    except Exception as e:
        print(f"Optimization error: {e}")
        return None

if __name__ == "__main__":
    # Example usage for testing
    from data_fetcher import fetch_data
    test_tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN']
    test_start = '2020-01-01'
    test_end = '2023-12-31'
    
    log_returns, _ = fetch_data(test_tickers, test_start, test_end)
    
    if log_returns is not None:
        opt_portfolio = optimize_portfolio(log_returns)
        print("--- Optimal Portfolio (Max Sharpe Ratio) ---")
        for i, ticker in enumerate(opt_portfolio['tickers']):
            print(f"  {ticker}: {opt_portfolio['weights'][i]*100:.2f}%")
        print("------------------------------------------")
        print(f"Expected Annual Return: {opt_portfolio['return']*100:.2f}%")
        print(f"Expected Annual Volatility: {opt_portfolio['volatility']*100:.2f}%")
        print(f"Sharpe Ratio: {opt_portfolio['sharpe_ratio']:.2f}")