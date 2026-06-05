"""
Hybrid OU-GBM Monte Carlo Simulation
=====================================
 
Model Description
-----------------
This simulation models a stock price S(t) whose log-price X(t) = log(S(t))
follows a mean-reverting Ornstein-Uhlenbeck (OU) process with a time-varying
mean that incorporates a GBM-style linear drift. 
Was used for the stock Dominion energy ticker is D. This stock is a regulated
utility and these stocks tend to have very stable and predictable growth, which
is why I chose this model.
 
Parameters (Calculated in Excel using historical stock price)
-----------------------------------
    theta_OU : mean-reversion speed
    mu_OU    : long-run OU mean of log-price
    sigma_OU : volatility of log-price
    mu_GBM   : drift rate of the time-varying mean (annualised)
    S0       : initial stock price
 

"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
 
 
# ---------------------------------------------------------------------------
# Model Parameters
# ---------------------------------------------------------------------------
 
theta_OU = 0.292867379   # Mean-reversion speed (yr^-1)
mu_OU    = 4.123862897   # Long-run mean of log-price
sigma_OU = 0.012755852   # Volatility of log-price (yr^-0.5)
mu_GBM   = 0.113645701   # GBM drift applied to time-varying mean (yr^-1)
S0       = 61.47         # Initial stock price
 
# ---------------------------------------------------------------------------
# Simulation Settings
# ---------------------------------------------------------------------------
 
T               = 5    # Time horizon (years)
steps_per_year  = 252  # Trading days per year
n_steps         = T * steps_per_year
dt              = 1 / steps_per_year
n_paths         = 5000  # Number of Monte Carlo paths
RANDOM_SEED     = 42    # For reproducibility
N_PLOT_PATHS    = 100   # Paths to display in the sample plot
 
# ---------------------------------------------------------------------------
# Pre-compute constants (exact discretisation)
# ---------------------------------------------------------------------------
 
exp_neg_theta_dt = np.exp(-theta_OU * dt)
var_factor       = (sigma_OU**2 / (2 * theta_OU)) * (1 - np.exp(-2 * theta_OU * dt))
std_increment    = np.sqrt(var_factor)
 
# ---------------------------------------------------------------------------
# Allocate arrays
# ---------------------------------------------------------------------------
 
X = np.zeros((n_paths, n_steps))   # Log-price paths
S = np.zeros((n_paths, n_steps))   # Price paths
 
X[:, 0] = np.log(S0)
S[:, 0] = S0
 
# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------
 
rng = np.random.default_rng(RANDOM_SEED)
 
for t in range(1, n_steps):
    time_years = t * dt
 
    # Time-varying mean: OU long-run level shifted by GBM drift
    m_t = mu_OU + mu_GBM * time_years
 
    # Conditional mean of X(t) given X(t-1)
    mu_cond = X[:, t-1] * exp_neg_theta_dt + m_t * (1 - exp_neg_theta_dt)
 
    Z = rng.standard_normal(size=n_paths)
    X[:, t] = mu_cond + std_increment * Z
    S[:, t] = np.exp(X[:, t])
 
# ---------------------------------------------------------------------------
# Extract outputs
# ---------------------------------------------------------------------------
 
final_prices = S[:, -1]
 
dates   = pd.bdate_range(start="2025-01-01", periods=n_steps)
sim_df  = pd.DataFrame(S.T, index=dates)
 
final_df = pd.DataFrame({"FinalPrices": final_prices})
final_df.to_csv("dominion_GBMOU_base2.csv", index=False)
print("Final prices saved to dominion_GBMOU_base2.csv")
 
# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
 
print("\n--- Final Price Distribution ---")
print(f"  Mean    : {final_prices.mean():.4f}")
print(f"  Std Dev : {final_prices.std():.4f}")
print(f"  5th pct : {np.percentile(final_prices, 5):.4f}")
print(f"  Median  : {np.median(final_prices):.4f}")
print(f"  95th pct: {np.percentile(final_prices, 95):.4f}")
 
# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
 
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
 
ax1 = fig.add_subplot(gs[0, :])   # Sample paths  (full width)
ax2 = fig.add_subplot(gs[1, 0])   # Final price histogram
ax3 = fig.add_subplot(gs[1, 1])   # Log-price paths
 
# --- Sample price paths ---
idx = rng.choice(n_paths, size=N_PLOT_PATHS, replace=False)
for i in idx:
    ax1.plot(dates, S[i], lw=0.4, alpha=0.35, color="steelblue")
 
# Overlay percentile fan
pct5  = np.percentile(S, 5,  axis=0)
pct50 = np.percentile(S, 50, axis=0)
pct95 = np.percentile(S, 95, axis=0)
 
ax1.fill_between(dates, pct5, pct95, alpha=0.15, color="steelblue", label="5–95th pct")
ax1.plot(dates, pct50, color="navy", lw=1.5, label="Median")
ax1.axhline(S0, color="red", lw=1, ls="--", label=f"S₀ = {S0}")
ax1.set_title(f"OU-GBM Hybrid — {n_paths:,} Simulated Paths over {T} Years", fontsize=13)
ax1.set_xlabel("Date")
ax1.set_ylabel("Stock Price")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
 
# --- Final price histogram ---
ax2.hist(final_prices, bins=80, color="steelblue", edgecolor="white", linewidth=0.3, alpha=0.85)
ax2.axvline(np.mean(final_prices),   color="red",    lw=1.5, ls="--", label=f"Mean={np.mean(final_prices):.2f}")
ax2.axvline(np.median(final_prices), color="orange", lw=1.5, ls="--", label=f"Median={np.median(final_prices):.2f}")
ax2.set_title("Distribution of Final Prices (T=5yr)", fontsize=11)
ax2.set_xlabel("Final Price")
ax2.set_ylabel("Frequency")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
 
# --- Log-price paths ---
for i in idx[:50]:
    ax3.plot(dates, X[i], lw=0.4, alpha=0.35, color="darkorange")
 
log_mean = np.mean(X, axis=0)
ax3.plot(dates, log_mean, color="darkred", lw=1.5, label="Mean log-price")
 
# Theoretical time-varying mean m(t)
t_arr = np.arange(n_steps) * dt
m_theory = mu_OU + mu_GBM * t_arr
ax3.plot(dates, m_theory, color="black", lw=1.5, ls="--", label="m(t) = μ_OU + μ_GBM·t")
 
ax3.set_title("Log-Price Paths X(t) = log S(t)", fontsize=11)
ax3.set_xlabel("Date")
ax3.set_ylabel("Log-Price")
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)
 
fig.suptitle("Hybrid OU-GBM Monte Carlo — Dominion Energy (Illustrative)", fontsize=14, y=1.01)
plt.savefig("ou_gbm_paths.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved to ou_gbm_paths.png")
 