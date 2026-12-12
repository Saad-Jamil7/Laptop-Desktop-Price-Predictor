"""Statistical analysis for the price predictor. Run beside computer_prices_all.csv."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBRegressor

d = pd.read_csv("computer_prices_all.csv")
wh = d.resolution.str.split("x", expand=True).astype(int)
d["ppi"] = np.hypot(wh[0], wh[1]) / d.display_size_in
d["ssd_gb"] = np.where(d.storage_type != "HDD", d.storage_gb, 0)
d["hdd_gb"] = np.where(d.storage_type == "HDD", d.storage_gb, 0)
d["log_price"] = np.log(d.price)
print("storage types:", d.storage_type.unique())
print("Apple-brand OS:", d[d.brand == "Apple"].os.unique(),
      "| non-Apple rows running macOS:", ((d.brand != "Apple") & (d.os == "macOS")).sum())

# 1. Does price differ by CPU tier? (Kruskal-Wallis with effect size)
for col in ["cpu_tier", "gpu_tier"]:
    groups = [g.price.values for _, g in d.groupby(col)]
    H, p = stats.kruskal(*groups)
    print(f"{col}: H={H:.0f} p={p:.3g} epsilon^2={H/(len(d)-1):.2f} "
          f"medians {[round(float(np.median(g))) for g in groups]}")

# 2. Apple premium, before and after controlling for specs (OLS on log price)
apple = (d.brand == "Apple").astype(int)
print(f"raw Apple median premium: {d[apple == 1].price.median()/d[apple == 0].price.median()-1:.1%}")
specs = ["cpu_tier", "gpu_tier", "cpu_cores", "ram_gb", "vram_gb", "storage_gb", "release_year", "ppi"]
X = np.column_stack([np.ones(len(d)), apple, (d.device_type == "Laptop"), d[specs]]).astype(float)
y = d.log_price.values
beta = np.linalg.lstsq(X, y, rcond=None)[0]
res = y - X @ beta
inv = np.linalg.inv(X.T @ X)
cov = inv @ (X.T @ (X * res[:, None]**2)) @ inv   # robust standard errors
se = np.sqrt(np.diag(cov))
pct = lambda b: np.expm1(b)
print(f"adjusted Apple premium: {pct(beta[1]):.1%} CI [{pct(beta[1]-1.96*se[1]):.1%}, {pct(beta[1]+1.96*se[1]):.1%}]")

# 3. Per device type: mutual information, and XGBoost vs linear regression
num = ["release_year", "cpu_tier", "cpu_cores", "cpu_base_ghz", "gpu_tier", "vram_gb", "ram_gb",
       "storage_drive_count", "ssd_gb", "hdd_gb", "refresh_hz", "ppi", "weight_kg", "warranty_months"]
cat = ["brand", "os", "form_factor", "cpu_brand", "gpu_brand", "display_type"]
rng = np.random.default_rng(42)
for dt, extra in [("Laptop", "battery_wh"), ("Desktop", "psu_watts")]:
    s = d[d.device_type == dt]
    cols = num + [extra] + cat
    enc = s[cols].copy()
    enc[cat] = OrdinalEncoder().fit_transform(enc[cat])
    mi = mutual_info_regression(enc, s.log_price, discrete_features=[c in cat for c in cols],
                                random_state=42)
    print(f"\n{dt} (n={len(s)}) top mutual information:",
          pd.Series(mi, cols).nlargest(5).round(2).to_dict())

    tr, te = train_test_split(s, test_size=0.2, random_state=42)
    err = {}
    for name, model in [("linear", LinearRegression()),
                        ("xgboost", XGBRegressor(n_estimators=500, learning_rate=0.05,
                                                 max_depth=5, random_state=42))]:
        pipe = make_pipeline(ColumnTransformer(
            [("c", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough"), model)
        pred = np.exp(pipe.fit(tr[cols], tr.log_price).predict(te[cols]))
        err[name] = np.abs(te.price.values - pred)
        r2 = 1 - ((te.price - pred)**2).sum() / ((te.price - te.price.mean())**2).sum()
        print(f"{name}: MAE {err[name].mean():.1f}  R2(price) {r2:.3f}")
    boot = rng.integers(0, len(te), (2000, len(te)))
    for label, v in [("xgboost MAE", err["xgboost"]), ("linear - xgboost MAE", err["linear"] - err["xgboost"])]:
        lo, hi = np.percentile(v[boot].mean(axis=1), [2.5, 97.5])
        print(f"{label}: {v.mean():.1f}, 95% bootstrap CI [{lo:.1f}, {hi:.1f}]")
    print("Wilcoxon p =", f"{stats.wilcoxon(err['linear'], err['xgboost']).pvalue:.3g}")
