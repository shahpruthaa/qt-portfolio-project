# Person 5: UI/UX & Application Developer
# This script uses Streamlit to create an interactive web app
# that integrates all other modules.

import streamlit as st
import pandas as pd
import data_fetcher
import monte_carlo
import optimizer
import matplotlib.pyplot as plt
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="QT Portfolio Optimizer",
    page_icon="📊",
    layout="wide"
)

# --- Sidebar (User Inputs) ---
with st.sidebar:
    # --- FIX IS HERE ---
    # Replaced deprecated 'use_column_width' with 'use_container_width'
    st.image("https://placehold.co/300x100/000000/FFFFFF?text=QT+Project", use_container_width=True)
    # --- END FIX ---
    st.title("Portfolio Optimizer")
    
    st.header("1. Define Assets")
    ticker_string = st.text_input(
        "Enter stock tickers (comma-separated)",
        "AAPL,MSFT,GOOG,AMZN,TSLA"
    )
    
    st.header("2. Define Time Range")
    start_date = st.date_input("Start Date", pd.to_datetime('2020-01-01'))
    end_date = st.date_input("End Date", pd.to_datetime('today'))
    
    st.header("3. Define Simulation")
    num_simulations = st.number_input("Number of Monte Carlo Portfolios", 1000, 50000, 10000, 1000)
    
    analyze_button = st.button("Run Quantitative Analysis", type="primary", use_container_width=True)

# --- Main Page ---
st.title("📊 Quantitative Techniques: Portfolio Optimizer")
st.subheader("A Python application demonstrating Monte Carlo simulation and Markowitz optimization.")

if analyze_button:
    # 1. Validate inputs
    tickers = [t.strip().upper() for t in ticker_string.split(',') if t.strip()]
    if not tickers:
        st.error("Please enter at least one valid ticker.")
    elif end_date <= start_date:
        st.error("End Date must be after Start Date.")
    else:
        try:
            # --- Run Analysis (All 5 team members' work comes together here) ---
            st.toast(f"Fetching data for {', '.join(tickers)}...")
            
            with st.spinner(f"[Person 1] Fetching {len(tickers)} assets from {start_date} to {end_date}..."):
                log_returns, prices = data_fetcher.fetch_data(tickers, start_date, end_date)
            
            if log_returns is None or log_returns.empty or prices.empty:
                st.error("Error fetching data. Check tickers or try a different date range.")
            else:
                st.success("✅ Data Fetched Successfully.")
                
                # --- Run Optimization & Simulation ---
                with st.spinner("[Person 3] Running optimization to find Max Sharpe portfolio..."):
                    opt_portfolio = optimizer.optimize_portfolio(log_returns)
                
                with st.spinner(f"[Person 2] Running {num_simulations} Monte Carlo simulations..."):
                    mc_results_df = monte_carlo.run_simulation(log_returns, prices, num_simulations, 252)

                st.success("✅ Analysis Complete.")

                # --- Display Results ---
                
                # Row 1: Optimal Portfolio
                st.header(f"Optimal Portfolio (Max Sharpe Ratio: {opt_portfolio['sharpe_ratio']:.2f})")
                col1, col2, col3 = st.columns([1, 1, 1])
                
                with col1:
                    st.metric("Expected Annual Return", f"{opt_portfolio['return']*100:.2f}%")
                
                with col2:
                    st.metric("Expected Annual Volatility", f"{opt_portfolio['volatility']*100:.2f}%")

                with col3:
                    st.subheader("Optimal Weights")
                    weights_df = pd.DataFrame({
                        'Asset': opt_portfolio['tickers'],
                        'Weight': opt_portfolio['weights']
                    })
                    
                    # --- FIX IS HERE ---
                    # Changed min_val to min_value and max_val to max_value
                    st.dataframe(weights_df, 
                                 column_config={"Weight": st.column_config.ProgressColumn("Weight", format="%.2f%%", min_value=0, max_value=1)},
                                 hide_index=True, use_container_width=True)
                    # --- END FIX ---

                # Row 2: Plots
                st.header("Visual Analysis")
                
                plot_col1, plot_col2 = st.columns(2)
                
                with plot_col1:
                    st.subheader("Monte Carlo Simulation (Efficient Frontier)")
                    # Plot 1: Efficient Frontier from Monte Carlo
                    fig1, ax1 = plt.subplots(figsize=(10, 6))
                    scatter = ax1.scatter(mc_results_df['Volatility'], mc_results_df['Return'], c=mc_results_df['SharpeRatio'], cmap='viridis', marker='o', s=10, alpha=0.5)
                    plt.colorbar(scatter, ax=ax1, label='Sharpe Ratio')
                    ax1.set_title(f'Monte Carlo Simulation ({num_simulations} Portfolios)')
                    ax1.set_xlabel('Annual Volatility (Risk)')
                    ax1.set_ylabel('Annual Return')
                    
                    # Plot the optimal portfolio
                    ax1.scatter(opt_portfolio['volatility'], opt_portfolio['return'], c='red', marker='*', s=200, label='Optimal Portfolio (Max Sharpe)')
                    
                    ax1.legend()
                    ax1.grid(True, linestyle='--', alpha=0.5)
                    st.pyplot(fig1)

                with plot_col2:
                    st.subheader("Historical Price Performance")
                    # Plot 2: Price History
                    fig2, ax2 = plt.subplots(figsize=(10, 6))
                    (prices / prices.iloc[0]).plot(ax=ax2, figsize=(10, 6)) # Normalized prices
                    ax2.set_title('Historical Price Performance (Normalized)')
                    ax2.set_ylabel('Normalized Price ($1 Start)')
                    ax2.set_xlabel('Date')
                    ax2.grid(True, linestyle='--', alpha=0.5)
                    ax2.legend()
                    st.pyplot(fig2)
                
                # Row 3: Raw Data
                with st.expander("Show Raw Price Data"):
                    st.dataframe(prices)
                
                with st.expander("Show Monte Carlo Simulation Results"):
                    st.dataframe(mc_results_df)

        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")

else:
    st.info("Click the 'Run Quantitative Analysis' button in the sidebar to begin.")