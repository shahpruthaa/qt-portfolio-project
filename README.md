Python Quantitative Techniques Project: Portfolio Optimizer

This project is a multi-file Python application that demonstrates several quantitative techniques (Monte Carlo simulation, Portfolio Optimization) to build a financial analysis tool.

Project Structure

This project is designed to show the work of a 5-person team:

data_fetcher.py: Module for fetching data (Person 1).

monte_carlo.py: Module for running MC simulations (Person 2).

optimizer.py: Module for portfolio optimization (Person 3).

main_report.py: Script to run a static analysis and generate plots (Person 4).

app.py: Interactive Streamlit web application (Person 5).

requirements.txt: All project dependencies.

Project Report.md: The formal write-up for the project.

Setup & Installation

Create a Virtual Environment:

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install Dependencies:

pip install -r requirements.txt


How to Run the Project

You can run the project in two ways:

1. Run the Static Report (Person 4's Work)

This will run the analysis for a predefined list of tickers, print a report to your terminal, and save plots to your local directory.

python main_report.py


2. Run the Interactive Web App (Person 5's Work)

This is the main deliverable. It will launch a web application in your browser.

streamlit run app.py


You can then enter your own stock tickers and see the analysis performed live.