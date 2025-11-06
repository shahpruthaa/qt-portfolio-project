# Person 1: Lead Developer & Reporting
# This script integrates all modules to produce a static, text-based report
# and save visualization plots.

import data_fetcher
import monte_carlo
import optimizer
import matplotlib.pyplot as plt

# --- 1. Define Parameters ---
TICKERS = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA']
START_DATE = '2020-01-01'
END_DATE = '2023-12-31'
NUM_SIMULATIONS = 10000

def generate_report():
    print("==================================================")
    print("   QUANTITATIVE TECHNIQUES PORTFOLIO ANALYSIS   ")
    print("==================================================")
    print(f"Portfolio: {', '.join(TICKERS)}")
    print(f"Period: {START_DATE} to {END_DATE}\n")

    # --- 2. Person 1 (Data): Fetch Data ---
    print("[Task 1] Fetching historical data...")
    log_returns, prices = data_fetcher.fetch_data(TICKERS, START_DATE, END_DATE)
    
    if log_returns is None:
        print("Failed to fetch data. Exiting.")
        return

    print("Data fetched successfully.\n")

    # --- 3. Person 3 (Optimization): Find Optimal Portfolio ---
    print("[Task 2] Optimizing portfolio for max Sharpe Ratio...")
    opt_portfolio = optimizer.optimize_portfolio(log_returns)
    
    if opt_portfolio is None:
        print("Failed to optimize portfolio. Exiting.")
        return

    print("\n--- Optimal Portfolio (Max Sharpe Ratio) ---")
    for i, ticker in enumerate(opt_portfolio['tickers']):
        print(f"  {ticker}: {opt_portfolio['weights'][i]*100:.2f}%")
    print("------------------------------------------")
    print(f"Expected Annual Return: {opt_portfolio['return']*100:.2f}%")
    print(f"Expected Annual Volatility: {opt_portfolio['volatility']*100:.2f}%")
    print(f"Sharpe Ratio: {opt_portfolio['sharpe_ratio']:.2f}\n")

    # --- 4. Person 2 (Simulation): Run Monte Carlo ---
    print(f"[Task 3] Running {NUM_SIMULATIONS} portfolio simulations (Efficient Frontier)...")
    mc_results_df = monte_carlo.run_simulation(log_returns, prices, NUM_SIMULATIONS, 252)
    print("Simulation complete.\n")

    # --- 5. Person 4 (Reporting): Generate Visualizations ---
    print("[Task 4] Generating and saving plots...")
    
    # Plot 1: Efficient Frontier from Monte Carlo
    plt.figure(figsize=(12, 7))
    plt.scatter(mc_results_df['Volatility'], mc_results_df['Return'], c=mc_results_df['SharpeRatio'], cmap='viridis', marker='o', s=10, alpha=0.5)
    plt.colorbar(label='Sharpe Ratio')
    plt.title(f'Monte Carlo Simulation - Efficient Frontier ({NUM_SIMULATIONS} Portfolios)')
    plt.xlabel('Annual Volatility (Risk)')
    plt.ylabel('Annual Return')
    
    # Plot the optimal portfolio
    plt.scatter(opt_portfolio['volatility'], opt_portfolio['return'], c='red', marker='*', s=200, label='Optimal Portfolio (Max Sharpe)')
    
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('efficient_frontier.png')
    print("Saved 'efficient_frontier.png'")

    # Plot 2: Price History
    plt.figure(figsize=(12, 7))
    (prices / prices.iloc[0] * 100).plot(figsize=(12, 7)) # Normalized prices
    plt.title('Historical Price Performance (Normalized)')
    plt.ylabel('Normalized Price ($100 Start)')
    plt.xlabel('Date')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig('price_history.png')
    print("Saved 'price_history.png'")

    print("\n==================================================")
    print("                REPORT COMPLETE                 ")
    print("==================================================")

if __name__ == "__main__":
    generate_report()