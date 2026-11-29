"""
AI Portfolio Risk Simulator
Educational Streamlit application for portfolio risk, Monte Carlo simulation,
stress testing, asset allocation, and SIP analysis.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Portfolio Risk Simulator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS = ["Equity", "Bonds", "Gold", "Real Estate", "Cash"]
DEFAULTS = {
    "Equity": {"return": 10.0, "vol": 18.0, "allocation": 50.0},
    "Bonds": {"return": 6.0, "vol": 7.0, "allocation": 25.0},
    "Gold": {"return": 7.0, "vol": 14.0, "allocation": 10.0},
    "Real Estate": {"return": 8.0, "vol": 12.0, "allocation": 10.0},
    "Cash": {"return": 4.0, "vol": 1.5, "allocation": 5.0},
}
DEFAULT_CORR = np.array([
    [1.00, -0.15,  0.05,  0.55,  0.05],
    [-0.15, 1.00,  0.10,  0.20,  0.25],
    [0.05,  0.10,  1.00,  0.05,  0.05],
    [0.55,  0.20,  0.05,  1.00,  0.10],
    [0.05,  0.25,  0.05,  0.10,  1.00],
])

# ---------- Utility functions ----------
def normalize_weights(weights):
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0, None)
    total = w.sum()
    if total <= 0:
        return np.ones_like(w) / len(w)
    return w / total

def nearest_psd_correlation(corr):
    """Symmetrize and gently repair a correlation matrix for simulation."""
    c = np.asarray(corr, dtype=float)
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.0)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.maximum(eigvals, 1e-8)
    repaired = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(repaired), 1e-12))
    repaired = repaired / np.outer(d, d)
    repaired = (repaired + repaired.T) / 2
    np.fill_diagonal(repaired, 1.0)
    return repaired

def portfolio_stats(weights, annual_returns, annual_vols, corr):
    w = normalize_weights(weights)
    mu = np.asarray(annual_returns, dtype=float) / 100.0
    sig = np.asarray(annual_vols, dtype=float) / 100.0
    covariance = np.outer(sig, sig) * corr
    p_return = float(w @ mu)
    p_var = float(w @ covariance @ w)
    p_vol = float(np.sqrt(max(p_var, 0)))
    sharpe = (p_return - 0.0) / p_vol if p_vol > 1e-12 else 0.0
    return p_return, p_vol, sharpe, covariance

def simulate_lump_sum(weights, annual_returns, annual_vols, corr, initial, years,
                      n_sims, inflation, annual_fee, seed):
    """Monthly correlated Monte Carlo; stores portfolio paths only (not asset tensors)."""
    weights = normalize_weights(weights)
    n_months = int(years * 12)
    mu_ann = np.asarray(annual_returns, dtype=float) / 100.0
    sigma_ann = np.asarray(annual_vols, dtype=float) / 100.0
    corr_sim = nearest_psd_correlation(corr)
    cov_month = np.outer(sigma_ann, sigma_ann) * corr_sim / 12.0
    # Monthly arithmetic drift adjusted for fee; this is an educational approximation.
    mu_month = mu_ann / 12.0 - annual_fee / 100.0 / 12.0
    rng = np.random.default_rng(seed)
    portfolio_paths = np.empty((n_sims, n_months + 1), dtype=np.float32)
    portfolio_paths[:, 0] = initial
    current = np.full(n_sims, initial, dtype=float)
    chol = np.linalg.cholesky(cov_month + np.eye(len(weights)) * 1e-12)
    for month in range(n_months):
        z = rng.standard_normal((n_sims, len(weights)))
        asset_returns = z @ chol.T + mu_month
        port_returns = asset_returns @ weights
        # Avoid mathematically implausible values below -100% in a month.
        port_returns = np.clip(port_returns, -0.95, None)
        current *= (1.0 + port_returns)
        portfolio_paths[:, month + 1] = current.astype(np.float32)
    terminal = current.copy()
    real_terminal = terminal / ((1 + inflation / 100.0) ** years)
    return portfolio_paths, terminal, real_terminal

def simulate_sip(weights, annual_returns, annual_vols, corr, monthly_contribution,
                 years, n_sims, inflation, annual_fee, seed):
    """Monthly SIP simulation, contribution made at the beginning of each month."""
    weights = normalize_weights(weights)
    n_months = int(years * 12)
    mu_ann = np.asarray(annual_returns, dtype=float) / 100.0
    sigma_ann = np.asarray(annual_vols, dtype=float) / 100.0
    corr_sim = nearest_psd_correlation(corr)
    cov_month = np.outer(sigma_ann, sigma_ann) * corr_sim / 12.0
    mu_month = mu_ann / 12.0 - annual_fee / 100.0 / 12.0
    rng = np.random.default_rng(seed)
    paths = np.empty((n_sims, n_months + 1), dtype=np.float32)
    paths[:, 0] = 0.0
    current = np.zeros(n_sims, dtype=float)
    chol = np.linalg.cholesky(cov_month + np.eye(len(weights)) * 1e-12)
    for month in range(n_months):
        current += monthly_contribution
        z = rng.standard_normal((n_sims, len(weights)))
        asset_returns = z @ chol.T + mu_month
        port_returns = np.clip(asset_returns @ weights, -0.95, None)
        current *= (1.0 + port_returns)
        paths[:, month + 1] = current.astype(np.float32)
    terminal = current.copy()
    contributions = monthly_contribution * n_months
    real_terminal = terminal / ((1 + inflation / 100.0) ** years)
    return paths, terminal, real_terminal, contributions

def risk_metrics(terminal, initial, years, inflation, monthly_contribution=0):
    terminal = np.asarray(terminal, dtype=float)
    base = max(float(initial), float(monthly_contribution) * int(years * 12), 1.0)
    total_contributions = float(initial) + float(monthly_contribution) * int(years * 12)
    losses = initial - terminal if monthly_contribution == 0 else total_contributions - terminal
    q05 = float(np.quantile(terminal, 0.05))
    q01 = float(np.quantile(terminal, 0.01))
    var95 = max(total_contributions - q05, 0.0)
    var99 = max(total_contributions - q01, 0.0)
    cvar95 = max(total_contributions - float(terminal[terminal <= q05].mean()), 0.0) if np.any(terminal <= q05) else var95
    cvar99 = max(total_contributions - float(terminal[terminal <= q01].mean()), 0.0) if np.any(terminal <= q01) else var99
    annualized = (terminal / base) ** (1 / max(years, 1e-9)) - 1
    return {
        "Expected terminal value": float(terminal.mean()),
        "Median terminal value": float(np.median(terminal)),
        "5th percentile": q05,
        "95th percentile": float(np.quantile(terminal, 0.95)),
        "Probability below contributions": float(np.mean(terminal < total_contributions)),
        "VaR 95% (currency)": var95,
        "VaR 99% (currency)": var99,
        "CVaR 95% (currency)": cvar95,
        "CVaR 99% (currency)": cvar99,
        "Expected annualized return": float(annualized.mean()),
        "Total Contributions": total_contributions,
        "Expected real terminal value": float((terminal / ((1 + inflation / 100) ** years)).mean()),
        "Maximum drawdown (median path)": np.nan,
    }

def calculate_max_drawdown(paths):
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = paths / np.maximum(running_max, 1e-9) - 1
    return float(np.median(np.min(drawdowns, axis=1)))

def risk_contributions(weights, annual_vols, corr):
    w = normalize_weights(weights)
    sig = np.asarray(annual_vols, dtype=float) / 100.0
    cov = np.outer(sig, sig) * corr
    total_var = float(w @ cov @ w)
    total_vol = np.sqrt(max(total_var, 0))
    if total_vol <= 1e-12:
        return np.zeros_like(w), total_vol
    marginal = cov @ w / total_vol
    component = w * marginal
    pct = component / total_vol
    return pct, total_vol

def sample_frontier(annual_returns, annual_vols, corr, n_points=2500, seed=123):
    rng = np.random.default_rng(seed)
    n_assets = len(annual_returns)
    random_weights = rng.dirichlet(np.ones(n_assets), size=n_points)
    mu = np.asarray(annual_returns, dtype=float) / 100.0
    sig = np.asarray(annual_vols, dtype=float) / 100.0
    cov = np.outer(sig, sig) * corr
    rets = random_weights @ mu
    vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", random_weights, cov, random_weights), 0))
    sharpe = np.divide(rets, vols, out=np.zeros_like(rets), where=vols > 0)
    df = pd.DataFrame({"Volatility": vols * 100, "Expected Return": rets * 100, "Sharpe (proxy)": sharpe})
    return df, random_weights

def money_fmt(value, currency):
    return f"{currency} {value:,.0f}"

def make_download(df, filename):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {filename} CSV",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}",
    )

# ---------- App header ----------
st.title("📊 AI Portfolio Risk Simulator")
st.markdown(
    "Explore portfolio allocation, risk, and possible future outcomes using Monte Carlo simulation. "
    "This is an educational model—not investment advice."
)
st.caption("Model assumptions are illustrative. Simulated outcomes are scenarios, not forecasts or guarantees.")

# ---------- Sidebar inputs ----------
st.sidebar.header("Simulation Settings")
currency = st.sidebar.selectbox("Currency display", ["₹ (INR)", "$ (USD)", "€ (EUR)", "£ (GBP)"], index=0)
currency_symbol = {"₹ (INR)": "₹", "$ (USD)": "$", "€ (EUR)": "€", "£ (GBP)": "£"}[currency]
initial_investment = st.sidebar.number_input("Initial lump-sum investment", min_value=0.0, value=100000.0, step=10000.0)
horizon_years = st.sidebar.slider("Investment horizon (years)", min_value=1, max_value=40, value=10)
n_sims = st.sidebar.select_slider("Monte Carlo simulations", options=[1000, 2500, 5000, 10000, 20000], value=5000)
inflation = st.sidebar.slider("Annual inflation assumption (%)", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
annual_fee = st.sidebar.slider("Annual portfolio fee (%)", min_value=0.0, max_value=3.0, value=0.25, step=0.05)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
st.sidebar.caption("Higher simulation counts and longer horizons require more memory and processing time.")

st.sidebar.subheader("Asset assumptions")
assumption_rows = []
for asset in ASSETS:
    c1, c2 = st.sidebar.columns(2)
    ret = c1.number_input(f"{asset} return (%)", min_value=-20.0, max_value=40.0, value=float(DEFAULTS[asset]["return"]), step=0.5, key=f"ret_{asset}")
    vol = c2.number_input(f"{asset} volatility (%)", min_value=0.0, max_value=80.0, value=float(DEFAULTS[asset]["vol"]), step=0.5, key=f"vol_{asset}")
    assumption_rows.append({"Asset": asset, "Expected Return (%)": ret, "Volatility (%)": vol})

assumptions_df = pd.DataFrame(assumption_rows)
annual_returns = assumptions_df["Expected Return (%)"].to_numpy()
annual_vols = assumptions_df["Volatility (%)"].to_numpy()

st.sidebar.subheader("Asset allocation")
allocation_values = []
for asset in ASSETS:
    allocation_values.append(
        st.sidebar.slider(
            f"{asset} allocation (%)",
            min_value=0, max_value=100,
            value=int(DEFAULTS[asset]["allocation"]),
            step=1,
            key=f"allocation_{asset}",
        )
    )
raw_weights = np.array(allocation_values, dtype=float)
weights = normalize_weights(raw_weights)
if raw_weights.sum() <= 0:
    st.sidebar.warning("All allocation inputs were zero; equal weights are used.")
elif abs(raw_weights.sum() - 100) > 0.01:
    st.sidebar.info(f"Allocation totals {raw_weights.sum():.0f}%; normalized to 100% for calculations.")
allocation_df = pd.DataFrame({"Asset": ASSETS, "Entered Allocation (%)": raw_weights, "Normalized Allocation (%)": weights * 100})

st.sidebar.subheader("Correlation assumptions")
corr_editor = pd.DataFrame(DEFAULT_CORR, index=ASSETS, columns=ASSETS)
edited_corr = st.sidebar.data_editor(
    corr_editor,
    key="correlation_editor",
    use_container_width=True,
    height=230,
)
corr = edited_corr.to_numpy(dtype=float)
corr = np.clip(corr, -1.0, 1.0)
corr = (corr + corr.T) / 2.0
np.fill_diagonal(corr, 1.0)
corr = nearest_psd_correlation(corr)

# ---------- Run simulations ----------
with st.spinner("Running Monte Carlo simulations..."):
    lump_paths, terminal_values, real_terminal, = simulate_lump_sum(
        weights, annual_returns, annual_vols, corr, initial_investment,
        horizon_years, n_sims, inflation, annual_fee, int(seed)
    )
    metrics = risk_metrics(terminal_values, initial_investment, horizon_years, inflation)
    metrics["Maximum drawdown (median path)"] = calculate_max_drawdown(lump_paths)
    sip_monthly = st.sidebar.number_input("Monthly SIP contribution", min_value=0.0, value=5000.0, step=500.0)
    sip_paths, sip_terminal, sip_real_terminal, sip_total_contributions = simulate_sip(
        weights, annual_returns, annual_vols, corr, sip_monthly,
        horizon_years, n_sims, inflation, annual_fee, int(seed) + 100
    )
    sip_metrics = risk_metrics(sip_terminal, 0, horizon_years, inflation, sip_monthly)
    sip_metrics["Maximum drawdown (median path)"] = calculate_max_drawdown(sip_paths)

# ---------- Main tabs ----------
tabs = st.tabs([
    "Overview", "Portfolio & Allocation", "Monte Carlo", "Risk Analytics",
    "Efficient Frontier", "Stress Testing", "SIP Analysis", "Portfolio Comparison", "Learning Center"
])

# Overview
with tabs[0]:
    st.subheader("Portfolio snapshot")
    p_return, p_vol, sharpe, covariance = portfolio_stats(weights, annual_returns, annual_vols, corr)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Expected annual return", f"{p_return*100:.2f}%")
    col2.metric("Annual volatility", f"{p_vol*100:.2f}%")
    col3.metric("Sharpe proxy", f"{sharpe:.2f}")
    col4.metric("Expected terminal wealth", money_fmt(metrics["Expected terminal value"], currency_symbol))
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Median terminal wealth", money_fmt(metrics["Median terminal value"], currency_symbol))
    col6.metric("Probability below starting value", f"{metrics['Probability below contributions']*100:.1f}%")
    col7.metric("95% CVaR", money_fmt(metrics["CVaR 95% (currency)"], currency_symbol))
    col8.metric("Median-path max drawdown", f"{metrics['Maximum drawdown (median path)']*100:.1f}%")

    left, right = st.columns(2)
    with left:
        alloc_fig = px.pie(allocation_df, values="Normalized Allocation (%)", names="Asset", hole=0.45, title="Portfolio allocation")
        st.plotly_chart(alloc_fig, use_container_width=True)
    with right:
        wealth_fig = px.histogram(x=terminal_values, nbins=60, title="Terminal wealth distribution", labels={"x": "Terminal wealth"})
        wealth_fig.add_vline(x=initial_investment, line_dash="dash", annotation_text="Initial investment")
        st.plotly_chart(wealth_fig, use_container_width=True)
    st.markdown("#### Key interpretation")
    st.write(
        f"With the current assumptions, the portfolio's modelled annual return is **{p_return*100:.2f}%** "
        f"and volatility is **{p_vol*100:.2f}%**. Monte Carlo outcomes vary because monthly returns are randomly generated "
        "and correlated across asset classes."
    )
    st.caption("For a SIP, the probability of ending below total contributions is shown separately in the SIP Analysis tab.")

# Portfolio allocation
with tabs[1]:
    st.subheader("Allocation and asset assumptions")
    st.dataframe(allocation_df.style.format({"Entered Allocation (%)": "{:.1f}", "Normalized Allocation (%)": "{:.2f}"}), use_container_width=True)
    st.dataframe(assumptions_df, use_container_width=True)
    st.markdown("#### Correlation matrix")
    st.dataframe(pd.DataFrame(corr, index=ASSETS, columns=ASSETS).style.format("{:.2f}"), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.treemap(allocation_df, path=["Asset"], values="Normalized Allocation (%)", title="Allocation treemap")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(assumptions_df, x="Asset", y="Volatility (%)", title="Assumed annual volatility")
        st.plotly_chart(fig, use_container_width=True)
    st.info("Allocation sliders are normalized automatically when their total is not exactly 100%.")

# Monte Carlo
with tabs[2]:
    st.subheader("Monte Carlo outcomes")
    years_axis = np.arange(horizon_years + 1)
    path_percentiles = np.percentile(lump_paths[:, ::12], [5, 25, 50, 75, 95], axis=0)
    fan_df = pd.DataFrame({
        "Year": years_axis,
        "5th percentile": path_percentiles[0],
        "25th percentile": path_percentiles[1],
        "Median": path_percentiles[2],
        "75th percentile": path_percentiles[3],
        "95th percentile": path_percentiles[4],
    })
    fan_fig = go.Figure()
    fan_fig.add_trace(go.Scatter(x=fan_df["Year"], y=fan_df["95th percentile"], mode="lines", line=dict(width=0), showlegend=False))
    fan_fig.add_trace(go.Scatter(x=fan_df["Year"], y=fan_df["5th percentile"], mode="lines", line=dict(width=0), fill="tonexty", name="5–95% range"))
    for name in ["25th percentile", "Median", "75th percentile"]:
        fan_fig.add_trace(go.Scatter(x=fan_df["Year"], y=fan_df[name], mode="lines", name=name))
    fan_fig.update_layout(title="Portfolio wealth percentile fan chart", xaxis_title="Year", yaxis_title=f"Wealth ({currency_symbol})")
    st.plotly_chart(fan_fig, use_container_width=True)

    terminal_hist = px.histogram(x=terminal_values, nbins=70, title="Terminal wealth distribution", labels={"x": f"Terminal wealth ({currency_symbol})"})
    st.plotly_chart(terminal_hist, use_container_width=True)
    sorted_terminal = np.sort(terminal_values)
    cdf = np.arange(1, len(sorted_terminal) + 1) / len(sorted_terminal)
    cdf_fig = px.line(x=sorted_terminal, y=cdf, title="Terminal wealth cumulative distribution", labels={"x": "Terminal wealth", "y": "Cumulative probability"})
    cdf_fig.add_vline(x=initial_investment, line_dash="dash", annotation_text="Initial investment")
    st.plotly_chart(cdf_fig, use_container_width=True)

    # Plot a manageable random sample of paths.
    sample_count = min(100, n_sims)
    rng_paths = np.random.default_rng(int(seed) + 999)
    path_indices = rng_paths.choice(n_sims, size=sample_count, replace=False)
    sample_fig = go.Figure()
    for idx in path_indices:
        sample_fig.add_trace(go.Scatter(x=np.arange(lump_paths.shape[1]) / 12, y=lump_paths[idx], mode="lines", opacity=0.18, showlegend=False))
    sample_fig.update_layout(title=f"Sample of {sample_count} simulated paths", xaxis_title="Years", yaxis_title=f"Wealth ({currency_symbol})")
    st.plotly_chart(sample_fig, use_container_width=True)
    st.download_button("Download terminal outcomes CSV", terminal_values.tofile if False else pd.DataFrame({"Terminal Wealth": terminal_values}).to_csv(index=False), file_name="monte_carlo_terminal_outcomes.csv", mime="text/csv")

# Risk analytics
with tabs[3]:
    st.subheader("Portfolio risk measures")
    risk_table = pd.DataFrame({
        "Metric": [
            "Expected terminal wealth", "Median terminal wealth", "5th percentile terminal wealth",
            "95th percentile terminal wealth", "Probability ending below contributions",
            "VaR 95%", "VaR 99%", "CVaR 95%", "CVaR 99%",
            "Expected annualized return (approx.)", "Expected real terminal wealth",
            "Median-path maximum drawdown",
        ],
        "Value": [
            metrics["Expected terminal value"], metrics["Median terminal value"],
            metrics["5th percentile"], metrics["95th percentile"],
            metrics["Probability below contributions"] * 100,
            metrics["VaR 95% (currency)"], metrics["VaR 99% (currency)"],
            metrics["CVaR 95% (currency)"], metrics["CVaR 99% (currency)"],
            metrics["Expected annualized return"] * 100,
            metrics["Expected real terminal value"],
            metrics["Maximum drawdown (median path)"] * 100,
        ],
        "Unit": [
            currency_symbol, currency_symbol, currency_symbol, currency_symbol, "%",
            currency_symbol, currency_symbol, currency_symbol, currency_symbol,
            "%", currency_symbol, "%",
        ],
    })
    st.dataframe(risk_table, use_container_width=True)
    st.markdown("**VaR** estimates a loss threshold at a confidence level. **CVaR** (expected shortfall) estimates average loss in the tail beyond that threshold. Here the loss baseline is the initial investment for lump sum.")
    rc, port_vol = risk_contributions(weights, annual_vols, corr)
    rc_df = pd.DataFrame({"Asset": ASSETS, "Risk contribution (%)": rc * 100})
    rc_fig = px.bar(rc_df, x="Asset", y="Risk contribution (%)", title="Contribution to portfolio volatility")
    st.plotly_chart(rc_fig, use_container_width=True)
    st.dataframe(rc_df, use_container_width=True)
    corr_fig = px.imshow(pd.DataFrame(corr, index=ASSETS, columns=ASSETS), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu", title="Asset correlation heatmap")
    st.plotly_chart(corr_fig, use_container_width=True)
    st.caption("Risk contributions can be negative for assets that hedge the portfolio; they sum approximately to 100% when total volatility is non-zero.")

# Efficient frontier
with tabs[4]:
    st.subheader("Efficient frontier approximation")
    frontier_df, frontier_weights = sample_frontier(annual_returns, annual_vols, corr, seed=int(seed))
    current_ret, current_vol, current_sharpe, _ = portfolio_stats(weights, annual_returns, annual_vols, corr)
    frontier_fig = px.scatter(frontier_df, x="Volatility", y="Expected Return", color="Sharpe (proxy)", title="Randomly sampled feasible portfolios", color_continuous_scale="Viridis")
    frontier_fig.add_trace(go.Scatter(x=[current_vol*100], y=[current_ret*100], mode="markers", marker=dict(size=14, symbol="star", color="red"), name="Current portfolio"))
    frontier_fig.update_layout(xaxis_title="Annual volatility (%)", yaxis_title="Expected annual return (%)")
    st.plotly_chart(frontier_fig, use_container_width=True)
    st.warning("This is a random-weight frontier approximation—not a formal optimization result. Returns and covariance are expressed consistently in percentage units for this chart.")
    # Show a few sampled portfolios with highest Sharpe proxy.
    top = frontier_df.nlargest(10, "Sharpe (proxy)").copy()
    st.dataframe(top.reset_index(drop=True), use_container_width=True)

# Stress testing
with tabs[5]:
    st.subheader("Scenario stress testing")
    scenario_shocks = {
        "Market crash": [-35, 5, 8, -25, 2],
        "Inflation shock": [-12, -8, 10, -10, 1],
        "Interest-rate shock": [-15, -10, -5, -12, 2],
        "Recession": [-25, 12, 5, -20, 3],
        "Technology sell-off": [-40, 3, 10, -10, 2],
        "Gold rally / equity weakness": [-20, 5, 25, -15, 2],
        "Real-estate crisis": [-18, 8, 5, -40, 2],
        "Severe multi-asset crisis": [-45, -12, 5, -35, 0],
    }
    stress_rows = []
    for scenario, shocks in scenario_shocks.items():
        portfolio_shock = float(weights @ (np.asarray(shocks) / 100.0))
        ending = initial_investment * (1 + portfolio_shock)
        stress_rows.append({"Scenario": scenario, "Portfolio shock (%)": portfolio_shock*100, "Illustrative value": ending})
    stress_df = pd.DataFrame(stress_rows).sort_values("Portfolio shock (%)")
    stress_fig = px.bar(stress_df, x="Scenario", y="Portfolio shock (%)", color="Portfolio shock (%)", title="Portfolio impact under illustrative shocks")
    stress_fig.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(stress_fig, use_container_width=True)
    st.dataframe(stress_df, use_container_width=True)
    st.markdown("#### Custom shock")
    custom_shocks = []
    custom_cols = st.columns(len(ASSETS))
    for i, asset in enumerate(ASSETS):
        custom_shocks.append(custom_cols[i].number_input(f"{asset} shock (%)", min_value=-100.0, max_value=100.0, value=0.0, step=5.0, key=f"custom_shock_{asset}"))
    custom_port_shock = float(weights @ (np.asarray(custom_shocks) / 100))
    st.metric("Custom portfolio shock", f"{custom_port_shock*100:.2f}%", f"{money_fmt(initial_investment*custom_port_shock, currency_symbol)} estimated change")
    st.caption("Stress shocks are instantaneous, simplified scenarios and do not represent a forecast or a complete crisis model.")

# SIP
with tabs[6]:
    st.subheader("Systematic Investment Plan (SIP)")
    total_contrib = sip_monthly * horizon_years * 12
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Monthly contribution", money_fmt(sip_monthly, currency_symbol))
    s2.metric("Total contributions", money_fmt(total_contrib, currency_symbol))
    s3.metric("Expected SIP terminal value", money_fmt(sip_metrics["Expected terminal value"], currency_symbol))
    s4.metric("Probability below contributions", f"{sip_metrics['Probability below contributions']*100:.1f}%")
    sip_percentiles = np.percentile(sip_paths[:, ::12], [5, 25, 50, 75, 95], axis=0)
    sip_fan = pd.DataFrame({
        "Year": np.arange(horizon_years + 1),
        "5th": sip_percentiles[0],
        "25th": sip_percentiles[1],
        "Median": sip_percentiles[2],
        "75th": sip_percentiles[3],
        "95th": sip_percentiles[4],
    })
    sip_fig = px.line(sip_fan, x="Year", y=["5th", "25th", "Median", "75th", "95th"], title="SIP portfolio growth percentiles")
    sip_fig.update_layout(yaxis_title=f"Portfolio value ({currency_symbol})")
    st.plotly_chart(sip_fig, use_container_width=True)
    sip_hist = px.histogram(x=sip_terminal, nbins=60, title="SIP terminal wealth distribution", labels={"x": "Terminal wealth"})
    sip_hist.add_vline(x=total_contrib, line_dash="dash", annotation_text="Total contributions")
    st.plotly_chart(sip_hist, use_container_width=True)
    st.markdown("#### SIP risk metrics")
    sip_summary = pd.DataFrame({
        "Metric": ["Expected terminal value", "Median terminal value", "5th percentile", "95th percentile", "VaR 95%", "CVaR 95%", "Approx. annualized return"],
        "Value": [
            sip_metrics["Expected terminal value"], sip_metrics["Median terminal value"],
            sip_metrics["5th percentile"], sip_metrics["95th percentile"],
            sip_metrics["VaR 95% (currency)"], sip_metrics["CVaR 95% (currency)"],
            sip_metrics["Expected annualized return"] * 100,
        ],
        "Unit": [currency_symbol, currency_symbol, currency_symbol, currency_symbol, currency_symbol, currency_symbol, "%"],
    })
    st.dataframe(sip_summary, use_container_width=True)
    st.caption("The SIP annualized return shown is a simplified wealth-based approximation, not an XIRR or money-weighted return. Contributions are assumed at the beginning of each month.")

# Portfolio comparison
with tabs[7]:
    st.subheader("Compare alternative allocations")
    st.write("Compare your current allocation with illustrative alternatives. Each alternative is simulated using the same market assumptions.")
    comparison = {
        "Current portfolio": weights,
        "Equity-heavy (70/15/5/5/5)": normalize_weights([70, 15, 5, 5, 5]),
        "Balanced (40/35/10/10/5)": normalize_weights([40, 35, 10, 10, 5]),
        "Conservative (20/50/10/10/10)": normalize_weights([20, 50, 10, 10, 10]),
        "Equal weight": np.ones(len(ASSETS))/len(ASSETS),
    }
    comparison_rows = []
    for name, w in comparison.items():
        exp_r, vol, sh, _ = portfolio_stats(w, annual_returns, annual_vols, corr)
        comparison_rows.append({"Portfolio": name, "Expected return (%)": exp_r*100, "Volatility (%)": vol*100, "Sharpe proxy": sh, **{asset: w[i]*100 for i, asset in enumerate(ASSETS)}})
    comparison_df = pd.DataFrame(comparison_rows)
    st.dataframe(comparison_df, use_container_width=True)
    comparison_fig = px.scatter(comparison_df, x="Volatility (%)", y="Expected return (%)", color="Portfolio", size="Sharpe proxy", title="Return–risk comparison")
    st.plotly_chart(comparison_fig, use_container_width=True)
    comparison_alloc = comparison_df.set_index("Portfolio")[ASSETS]
    alloc_fig = px.bar(comparison_alloc, barmode="stack", title="Alternative portfolio allocations")
    st.plotly_chart(alloc_fig, use_container_width=True)

# Learning Center
with tabs[8]:
    st.subheader("Learning center: finance and AI concepts")
    with st.expander("Monte Carlo simulation", expanded=True):
        st.write("Monte Carlo simulation generates many possible future paths by repeatedly sampling random returns under specified assumptions. The distribution is more informative than a single projected value, but it is only as realistic as the assumptions.")
    with st.expander("Diversification and correlation"):
        st.write("Diversification combines assets whose returns do not move perfectly together. Lower correlations can reduce portfolio volatility, though correlations may rise during market stress.")
    with st.expander("Value at Risk (VaR) and Conditional VaR (CVaR)"):
        st.write("VaR is a loss threshold at a selected confidence level. CVaR (expected shortfall) averages losses in the tail beyond VaR and can communicate severe-loss exposure more directly.")
    with st.expander("Risk contribution"):
        st.write("Risk contribution decomposes total portfolio volatility into asset-level components. It is not the same as capital allocation or return contribution.")
    with st.expander("Efficient frontier"):
        st.write("The efficient frontier represents portfolios offering the highest expected return for a given risk level. This app uses randomly sampled allocations to approximate the feasible set.")
    with st.expander("Stress testing"):
        st.write("Stress testing applies hypothetical shocks to assess sensitivity to adverse conditions. These scenarios are not probability-weighted forecasts.")
    with st.expander("Model limitations"):
        st.write("The model uses static expected returns, volatilities, correlations, and normally distributed monthly shocks. It does not model changing regimes, jumps, liquidity, taxes, behavioral decisions, or real-world constraints. It should not be used as investment advice.")

# ---------- Downloads / exports ----------
st.divider()
st.subheader("Download model outputs")
metrics_export = pd.DataFrame([metrics])
metrics_export["Portfolio expected return (%)"] = p_return * 100
metrics_export["Portfolio volatility (%)"] = p_vol * 100
metrics_export["Sharpe proxy"] = sharpe
col_a, col_b, col_c = st.columns(3)
with col_a:
    make_download(metrics_export, "portfolio_risk_metrics.csv")
with col_b:
    make_download(allocation_df, "portfolio_allocation.csv")
with col_c:
    make_download(assumptions_df, "asset_assumptions.csv")
st.download_button(
    "Download Monte Carlo terminal values",
    data=pd.DataFrame({"Terminal Wealth": terminal_values}).to_csv(index=False),
    file_name="monte_carlo_terminal_values.csv",
    mime="text/csv",
)
st.download_button(
    "Download SIP terminal values",
    data=pd.DataFrame({"SIP Terminal Wealth": sip_terminal}).to_csv(index=False),
    file_name="sip_terminal_values.csv",
    mime="text/csv",
)

st.divider()
st.caption("Educational use only. No guarantee of outcomes. This simulator is not financial, investment, tax, or legal advice.")
