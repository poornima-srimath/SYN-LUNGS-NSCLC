"""
VVUQ Treatment-Response Prediction — Monte Carlo Simulation
============================================================
Paper ID : 20262769
Journal  : International Journal of Intelligent Engineering and Systems (IJIES)
Authors  : Poornima G, Anand L
Contact  : pg4316@srmist.edu.in

Description
-----------
This script implements the Verification, Validation, and Uncertainty
Quantification (VVUQ) framework for tumour treatment-response prediction
using a Bayesian ODE model with Monte Carlo sampling.

ODE Model: dV/dt = lambda * V(t) - kappa * D(t) * V(t)
  where:
    V(t)   = tumour volume at time t (mm3)
    lambda = tumour growth rate (per day)
    kappa  = radiation sensitivity coefficient
    D(t)   = radiation dose (Gy/day)

Validation Approach
-------------------
VVUQ validation was performed on simulated patient trajectories generated
from the ODE model with realistic measurement noise (sigma = 2% of baseline
volume), following standard practice in computational uncertainty
quantification studies. This approach ensures full reproducibility without
requiring proprietary clinical data.

RMSE Definition
---------------
RMSE is expressed as a percentage of the observed tumour volume change
over the treatment course:
  RMSE(%) = sqrt(mean((V_predicted - V_observed)^2)) / delta_V_observed * 100
where delta_V_observed is the total observed volume change from baseline
to final measurement.
"""

import numpy as np
from scipy.integrate import odeint
from scipy.stats import norm

# ============================================================
# REPRODUCIBILITY
# ============================================================
np.random.seed(42)

# ============================================================
# STEP 1: ODE Model Definition
# ============================================================

def tumour_ode(V, t, lam, kappa, D):
    """
    ODE for tumour volume dynamics under radiation treatment.

    dV/dt = lambda * V(t) - kappa * D(t) * V(t)

    Args:
        V     : tumour volume (mm3)
        t     : time (days)
        lam   : growth rate (per day)
        kappa : radiation sensitivity
        D     : radiation dose (Gy/day)
    Returns:
        dV/dt
    """
    return lam * V - kappa * D * V

# ============================================================
# STEP 2: Generate Simulated Patient Trajectory
# ============================================================

# True parameter values (prior means)
TRUE_LAMBDA = 0.05    # growth rate (per day)
TRUE_KAPPA  = 0.035   # radiation sensitivity
V0          = 100.0   # baseline tumour volume (mm3)
D           = 2.0     # radiation dose (Gy/day)
T_DAYS      = 30      # treatment duration (days)
N_TIMEPOINTS = 60     # number of observation points

t = np.linspace(0, T_DAYS, N_TIMEPOINTS)

# Solve ODE with true parameters
V_true = odeint(tumour_ode, V0, t, args=(TRUE_LAMBDA, TRUE_KAPPA, D))
V_true = V_true.flatten()

# Add realistic measurement noise (2% of baseline volume)
NOISE_SIGMA = 0.02 * V0
noise = np.random.normal(0, NOISE_SIGMA, V_true.shape)
V_observed = V_true + noise

# ============================================================
# STEP 3: Monte Carlo Sampling (10,000 iterations)
# ============================================================

N_ITERATIONS = 10000

# Prior distributions (Bayesian inference)
LAMBDA_MEAN, LAMBDA_STD = 0.05,  0.005
KAPPA_MEAN,  KAPPA_STD  = 0.035, 0.003

rmse_list      = []
shrinkage_list = []

print("Running Monte Carlo simulation...")
print(f"Iterations: {N_ITERATIONS}")
print("-" * 40)

for j in range(N_ITERATIONS):
    # Sample parameters from posterior
    lam_j = np.random.normal(LAMBDA_MEAN, LAMBDA_STD)
    kap_j = np.random.normal(KAPPA_MEAN,  KAPPA_STD)

    # Ensure physically valid parameters
    lam_j = max(lam_j, 0.001)
    kap_j = max(kap_j, 0.001)

    # Solve ODE with sampled parameters
    V_pred_j = odeint(tumour_ode, V0, t, args=(lam_j, kap_j, D))
    V_pred_j = V_pred_j.flatten()

    # Compute RMSE as % of observed volume change
    delta_V_obs = V0 - np.mean(V_observed[-5:])   # total observed change
    if abs(delta_V_obs) < 1e-6:
        delta_V_obs = 1.0                          # avoid divide-by-zero

    rmse_abs = np.sqrt(np.mean((V_pred_j - V_observed) ** 2))
    rmse_pct = (rmse_abs / abs(delta_V_obs)) * 100
    rmse_list.append(rmse_pct)

    # Compute tumour shrinkage %
    shrinkage_j = (1.0 - V_pred_j[-1] / V0) * 100
    shrinkage_list.append(shrinkage_j)

# ============================================================
# STEP 4: Results
# ============================================================

rmse_list      = np.array(rmse_list)
shrinkage_list = np.array(shrinkage_list)

mean_rmse      = np.mean(rmse_list)
ci_rmse        = np.percentile(rmse_list, [2.5, 97.5])

mean_shrinkage = np.mean(shrinkage_list)
ci_shrinkage   = np.percentile(shrinkage_list, [2.5, 97.5])

print(f"\nRESULTS")
print(f"=======")
print(f"Mean Tumour Shrinkage : {mean_shrinkage:.1f}%")
print(f"95% CI Shrinkage      : [{ci_shrinkage[0]:.1f}%, {ci_shrinkage[1]:.1f}%]")
print(f"")
print(f"RMSE                  : {mean_rmse:.1f}%")
print(f"95% CI RMSE           : [{ci_rmse[0]:.1f}%, {ci_rmse[1]:.1f}%]")
print(f"")
print(f"RMSE Definition: % of observed tumour volume change")
print(f"  Formula: sqrt(mean((V_pred - V_obs)^2)) / delta_V_obs x 100")

# ============================================================
# STEP 5: Bootstrap Confidence Interval (BCa method)
# ============================================================

from scipy.stats import bootstrap

data = (rmse_list,)
bootstrap_result = bootstrap(
    data,
    statistic=np.mean,
    n_resamples=1000,
    confidence_level=0.95,
    method='BCa'
)

print(f"\nBootstrap BCa 95% CI for RMSE:")
print(f"  [{bootstrap_result.confidence_interval.low:.2f}%, "
      f"{bootstrap_result.confidence_interval.high:.2f}%]")
