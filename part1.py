import math
import numpy as np
from helper import load, write_results

X, y, value = load()
x4 = X[:, 3]          # X4 avg_monthly_inflow
n = len(value)
items = []

# 1.1
mean_value = value.mean()
sd_value = value.std(ddof=1)
se_value = sd_value / math.sqrt(n)
ci_low = mean_value - 1.96 * se_value
ci_high = mean_value + 1.96 * se_value
items += [("n", n), ("mean_value", mean_value), ("sd_value", sd_value), ("se_value", se_value),
          ("ci95_low", ci_low), ("ci95_high", ci_high)]

# 1.2
z_stat = (mean_value - 8.0) / se_value
items += [("z_stat", z_stat), ("reject_h0", abs(z_stat) > 1.96)]

# 1.3
n_required = math.ceil((1.96 * sd_value / 0.5) ** 2)
items += [("n_required", n_required)]

# 1.4 closed form
cov = np.sum((x4 - x4.mean()) * (value - value.mean())) / (n - 1)
var = np.sum((x4 - x4.mean()) ** 2) / (n - 1)
reg_slope = cov / var
reg_intercept = value.mean() - reg_slope * x4.mean()
fitted = reg_intercept + reg_slope * x4
tss = np.sum((value - value.mean()) ** 2)
ess = np.sum((fitted - value.mean()) ** 2)
rss = np.sum((value - fitted) ** 2)
items += [("reg_slope", reg_slope), ("reg_intercept", reg_intercept),
          ("tss_equals_ess_plus_rss", abs(tss - ess - rss) < 1e-6 * tss),
          ("r2", 1 - rss / tss), ("rmse", math.sqrt(rss / n)),
          ("mae", np.mean(np.abs(value - fitted)))]

# 1.5 gradient descent on standardised X4
mu4 = x4.mean()
sd4 = x4.std(ddof=1)
z = (x4 - mu4) / sd4
m, c = 0.0, 0.0
eta = 0.1


def cost(m, c):
    e = value - (m * z + c)
    return float(np.mean(e ** 2))


gd = {0: cost(m, c)}
for t in range(1, 501):
    e = value - (m * z + c)
    dm = -(2.0 / n) * np.sum(z * e)
    dc = -(2.0 / n) * np.sum(e)
    m, c = m - eta * dm, c - eta * dc
    if t in (1, 10, 100, 500):
        gd[t] = cost(m, c)
gd_slope = m / sd4
gd_intercept = c - m * mu4 / sd4
items += [("gd_J0", gd[0]), ("gd_J1", gd[1]), ("gd_J10", gd[10]), ("gd_J100", gd[100]),
          ("gd_J500", gd[500]), ("gd_slope", gd_slope), ("gd_intercept", gd_intercept),
          ("gd_slope_gap", abs(gd_slope - reg_slope))]


def funnel(fit, resid):
    order = np.argsort(fit, kind="stable")
    lo, hi = order[:400], order[400:]
    s_lo = resid[lo].std(ddof=1)
    s_hi = resid[hi].std(ddof=1)
    return s_lo, s_hi, s_hi / s_lo


# 1.6 funnel check on raw model
resid = value - fitted
s_lo, s_hi, ratio_raw = funnel(fitted, resid)
items += [("resid_sd_lower_raw", s_lo), ("resid_sd_upper_raw", s_hi), ("resid_sd_ratio_raw", ratio_raw)]

# log-log model
lx = np.log(x4)
ly = np.log(value)
lcov = np.sum((lx - lx.mean()) * (ly - ly.mean())) / (n - 1)
lvar = np.sum((lx - lx.mean()) ** 2) / (n - 1)
loglog_slope = lcov / lvar
loglog_intercept = ly.mean() - loglog_slope * lx.mean()
lfit = loglog_intercept + loglog_slope * lx
lres = ly - lfit
lss_tot = np.sum((ly - ly.mean()) ** 2)
lss_res = np.sum(lres ** 2)
loglog_r2 = 1 - lss_res / lss_tot
loglog_rmse = math.sqrt(lss_res / n)
loglog_adj_r2 = 1 - (1 - loglog_r2) * (n - 1) / (n - 1 - 1)
ls_lo, ls_hi, ratio_log = funnel(lfit, lres)
items += [("loglog_intercept", loglog_intercept), ("loglog_slope", loglog_slope),
          ("loglog_r2", loglog_r2), ("loglog_rmse", loglog_rmse),
          ("resid_sd_lower_log", ls_lo), ("resid_sd_upper_log", ls_hi), ("resid_sd_ratio_log", ratio_log)]

# 1.7 multiple regression by normal equation: ln(value) on ln(X4), X1, X2, X3, X5, X6, X7
D = np.column_stack([np.ones(n), lx, X[:, 0], X[:, 1], X[:, 2], X[:, 4], X[:, 5], X[:, 6]])
beta = np.linalg.solve(D.T @ D, D.T @ ly)
mr_fit = D @ beta
mr_ss_res = np.sum((ly - mr_fit) ** 2)
mr_r2 = 1 - mr_ss_res / lss_tot
p = 7
mr_adj_r2 = 1 - (1 - mr_r2) * (n - 1) / (n - p - 1)
for i, b in enumerate(beta):
    items.append((f"mr_beta_{i}", b))
items += [("mr_r2", mr_r2), ("mr_adj_r2", mr_adj_r2), ("loglog_adj_r2", loglog_adj_r2)]

write_results("outputs/part1_results.txt", items)
for k, v in items:
    print(k, v)
