
# ⚠️ AI Portfolio Risk Simulator

An interactive Streamlit application for portfolio risk analysis,
Monte Carlo simulation, investment scenario modeling,
financial risk measurement, and portfolio diversification.

This application is designed for AI for Finance workshops,
financial analytics courses, investment education, and
machine-learning demonstrations.

Students can change portfolio allocation, investment horizon,
asset return assumptions, volatility, correlations, and market
stress scenarios to examine how portfolio risk and potential
wealth accumulation change.

---

## 🚀 Features

### 1. Interactive Portfolio Dashboard

Explore portfolio characteristics through an interactive dashboard.

- Portfolio expected return
- Portfolio volatility
- Probability of loss
- Expected terminal wealth
- Median terminal wealth
- Value at Risk
- Conditional Value at Risk
- Maximum drawdown
- Asset allocation
- Risk contribution
- Monte Carlo growth fan charts

### 2. Monte Carlo Simulation

Generate thousands of hypothetical investment outcomes.

- 1,000 to 50,000 simulation runs
- Investment horizons from 1 to 30 years
- Monthly return simulation
- Correlated asset return modeling
- Random portfolio paths
- Terminal portfolio value distribution
- Probability density visualization
- Cumulative distribution function
- Sample simulation paths
- Percentile growth charts
- 5th, 25th, 50th, 75th and 95th percentile paths
- 1st and 99th percentile analysis
- Nominal wealth
- Inflation-adjusted wealth

### 3. Portfolio Asset Allocation

Build portfolios using:

- Equity
- Bonds
- Gold
- Real Estate
- Cash

Experiment with different allocations and investigate
the impact of diversification.

### 4. Portfolio Risk Analytics

Calculate and visualize:

- Expected portfolio return
- Annualized volatility
- Probability of loss
- Probability of profit
- Probability of 10% loss
- Probability of 20% loss
- Value at Risk (95%)
- Value at Risk (99%)
- Conditional Value at Risk (95%)
- Conditional Value at Risk (99%)
- Average maximum drawdown
- Median maximum drawdown
- Worst simulated maximum drawdown
- Probability of drawdown exceeding 20%
- Probability of drawdown exceeding 30%
- Probability of falling below total contributions

### 5. Portfolio Analytics

Visualizations include:

- Asset allocation pie chart
- Asset allocation treemap
- Asset expected return chart
- Asset volatility chart
- Risk-return scatter plot
- Correlation heatmap
- Risk contribution pie chart
- Allocation versus risk contribution
- Efficient frontier approximation
- Minimum-volatility portfolio
- Maximum-Sharpe sampled portfolio

### 6. Efficient Frontier

Explore the risk-return relationship across randomly generated
portfolio combinations.

- Random portfolio generation
- Expected return
- Portfolio volatility
- Sharpe ratio
- Risk-return scatter plot
- Current portfolio comparison
- Minimum volatility portfolio
- Maximum Sharpe portfolio

The displayed frontier is an approximation generated using
randomly sampled portfolios rather than a formal optimization
algorithm.

### 7. Stress Testing

Explore hypothetical financial market shocks.

Included scenarios:

- Market Crash
- Inflation Shock
- Interest Rate Shock
- Global Recession
- Technology Crash
- Gold Rally
- Real Estate Crisis
- Severe Crisis

Users can also define custom shocks for each asset.

Stress testing includes:

- Portfolio shock percentage
- Estimated portfolio loss
- Estimated portfolio value
- Asset-level shock heatmap
- Scenario comparison charts

### 8. Portfolio Comparison

Compare the existing portfolio with an alternative allocation.

- Current vs alternative allocation
- Expected return comparison
- Volatility comparison
- Probability of loss comparison
- VaR comparison
- CVaR comparison
- Expected terminal value
- Median terminal value
- Maximum drawdown comparison
- Terminal wealth distribution
- Risk-return comparison chart

### 9. SIP Simulator

Explore systematic monthly investment strategies.

- Monthly investment amount
- Initial investment
- Investment horizon
- Simulation runs
- Total contributions
- Expected wealth
- Median wealth
- Probability of wealth falling below contributions
- Terminal value distribution
- Wealth accumulation fan chart
- Percentile paths
- Contributions versus expected wealth
- Contributions versus median wealth

### 10. Learning Center

Educational explanations of:

- Portfolio theory
- Expected return
- Portfolio variance
- Portfolio volatility
- Diversification
- Correlation
- Monte Carlo simulation
- Value at Risk
- Conditional Value at Risk
- Maximum drawdown
- Efficient frontier
- Risk contribution
- Stress testing
- Systematic investment plans
- Simulation limitations

### 11. Interactive Financial Assumptions

Change assumptions dynamically:

- Expected annual asset returns
- Annual volatility
- Correlation between assets
- Inflation
- Portfolio fees
- Initial investment
- Monthly contribution
- Investment horizon
- Simulation runs
- Stress scenario
- Random seed

### 12. Downloadable Results

Export simulation results in CSV format.

Available downloads:

- Monte Carlo simulation results
- Portfolio allocation
- Portfolio comparison
- SIP simulation results
- Risk metrics
- Terminal values
- Annualized returns
- Maximum drawdown

---

## 🧠 Financial and AI Concepts Demonstrated

The application illustrates:

- Monte Carlo simulation
- Random number generation
- Multivariate probability distributions
- Portfolio theory
- Diversification
- Expected return
- Variance and covariance
- Correlation
- Risk-return trade-off
- Value at Risk
- Conditional Value at Risk
- Maximum drawdown
- Efficient frontier
- Risk contribution
- Stress testing
- Scenario analysis
- Inflation-adjusted wealth
- Systematic investment
- Uncertainty modeling

---

## 🛠️ Technology Stack

- Python
- Streamlit
- NumPy
- Pandas
- Plotly
- SciPy
- Scikit-learn

---

## 📥 Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-portfolio-risk-simulator.git
```

Navigate to the project folder:

```bash
cd ai-portfolio-risk-simulator
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

---

## ☁️ Deployment on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py` and `requirements.txt`.
3. Add the `README.md`.
4. Open Streamlit Community Cloud.
5. Connect your GitHub repository.
6. Select `app.py` as the application entry point.
7. Deploy.

---

## 📁 Repository Structure

```text
ai-portfolio-risk-simulator/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🎓 Suggested Classroom Experiments

### Experiment 1: Equity Exposure

Compare:

- 70% equity / 30% bonds
- 30% equity / 70% bonds

Observe changes in:

- Portfolio volatility
- Probability of loss
- VaR
- CVaR
- Maximum drawdown

### Experiment 2: Diversification

Create a portfolio containing:

- Equity
- Bonds
- Gold
- Cash

Investigate the effect of diversification.

### Experiment 3: Correlation

Change equity-bond correlation.

Observe how portfolio volatility changes.

### Experiment 4: Investment Horizon

Compare one-year, five-year, ten-year, and twenty-year
investment horizons.

Observe how the distribution of terminal wealth changes.

### Experiment 5: Market Crash

Enable the market crash scenario.

Investigate the effects on different asset allocations.

### Experiment 6: Inflation

Increase the inflation assumption.

Compare nominal and inflation-adjusted portfolio wealth.

### Experiment 7: SIP vs Lump Sum

Compare:

- Lump-sum investment
- Monthly investment
- Total contributions
- Expected wealth
- Median wealth
- Probability of loss

### Experiment 8: Risk Contribution

Compare portfolio allocation percentages with
risk contribution percentages.

Identify assets contributing disproportionately
to portfolio risk.

### Experiment 9: VaR vs CVaR

Examine the difference between the estimated loss threshold
and average losses in the tail beyond that threshold.

### Experiment 10: Portfolio Optimization

Generate random portfolios and examine the approximate
efficient frontier.

---

## ⚠️ Limitations

This application is designed for educational and research purposes.

It uses simplified statistical assumptions, including
correlated normally distributed return shocks.

Actual financial markets may exhibit:

- Fat-tailed distributions
- Volatility clustering
- Changing correlations
- Liquidity constraints
- Market regime changes
- Sudden crashes
- Behavioral effects
- Transaction costs
- Taxes
- Currency risk
- Inflation uncertainty

Monte Carlo results depend heavily on the assumptions supplied.

The results should not be interpreted as guaranteed
investment returns, forecasts, or personalized investment advice.

---

## 🔒 Privacy

The application does not require personal financial information,
external financial APIs, or API keys.

All simulations run locally within the Streamlit application.

---

## 📚 Educational Purpose

This project is intended for:

- AI for Finance workshops
- Financial analytics courses
- Investment education
- Portfolio management demonstrations
- Data science training
- Monte Carlo simulation teaching
- Financial risk management education

---

## 📄 License

MIT License

---

## Disclaimer

This application is an educational financial simulation.

It does not provide investment advice, portfolio recommendations,
guaranteed forecasts, or financial planning services.

All expected returns, volatilities, correlations, and scenarios
are hypothetical assumptions.

Users should consult qualified financial professionals
before making real investment decisions.
