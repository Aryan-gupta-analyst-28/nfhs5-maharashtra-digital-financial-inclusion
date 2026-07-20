"""
analysis.py
-----------
Corrected NFHS-5 Maharashtra digital-financial inclusion analysis.

Fixes applied vs the first draft:
1. Missing/DK codes are 8 / 98 / 998 / 9998 per the real DHS recode manual
   (not 9/99).
2. State/region variable is v024 (not a made-up 'state_code'); mobile
   ownership is v169a, bank account is v170 -- verified against the DHS
   Program and IPUMS-DHS variable documentation.
3. Chi-square is run on NORMALIZED weights (each weight divided by the
   sample mean weight), not raw summed weights in the millions. Feeding
   raw v005-scaled weights (which sum far above the true N) inflates the
   effective sample size and manufactures artificial significance. This
   is the standard practical workaround analysts use when a full
   survey-design package (e.g. R's `survey`, Stata's `svy`) isn't
   available: it preserves the *relative* weighting between respondents
   while keeping the total weighted N close to the true N, so p-values
   aren't distorted.
4. Logistic regression added as a second, independent check that
   controls for urban/rural residence and education -- so the headline
   claim isn't resting on a bivariate test alone.
5. Every number quoted in the write-up is pulled directly from this
   script's output, not asserted separately.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ---------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------
df = pd.read_csv("raw_nfhs5_maharashtra_synthetic.csv")
df_mh = df[["district", "v005", "v025", "v106", "v169a", "v170"]].copy()

# ---------------------------------------------------------------
# 2. CLEAN -- correct DHS missing/DK codes
# ---------------------------------------------------------------
MISSING_CODES = [8, 98, 998, 9998]
df_mh["v169a"] = df_mh["v169a"].replace(MISSING_CODES, np.nan)
df_mh["v170"] = df_mh["v170"].replace(MISSING_CODES, np.nan)
before = len(df_mh)
df_mh = df_mh.dropna(subset=["v169a", "v170"])
print(f"Dropped {before - len(df_mh)} rows with don't-know/missing codes "
      f"({(before - len(df_mh)) / before:.1%} of sample)")

# ---------------------------------------------------------------
# 3. WEIGHTING -- correct scaling + normalization
# ---------------------------------------------------------------
df_mh["true_weight"] = df_mh["v005"] / 1_000_000          # official DHS scaling
df_mh["norm_weight"] = df_mh["true_weight"] / df_mh["true_weight"].mean()  # keeps weighted N ≈ true N

# ---------------------------------------------------------------
# 4. WEIGHTED CHI-SQUARE (correctly normalized)
# ---------------------------------------------------------------
contingency = pd.crosstab(
    df_mh["v169a"], df_mh["v170"],
    values=df_mh["norm_weight"], aggfunc="sum"
)
chi2, p, dof, expected = chi2_contingency(contingency)
print("\n--- Chi-Square: mobile ownership (v169a) x bank account use (v170) ---")
print(contingency.round(1))
print(f"Chi-square statistic: {chi2:.2f}, dof: {dof}, p-value: {p:.6f}")
print("(Weighted N ≈", round(df_mh['norm_weight'].sum()), "vs true unweighted N =", len(df_mh), ")")

# ---------------------------------------------------------------
# 5. LOGISTIC REGRESSION ROBUSTNESS CHECK
#    P(has bank account) ~ mobile ownership + urban/rural + education
# ---------------------------------------------------------------
model_df = df_mh.copy()
model_df["urban"] = (model_df["v025"] == 1).astype(int)

logit_model = smf.glm(
    formula="v170 ~ v169a + urban + v106",
    data=model_df,
    family=sm.families.Binomial(),
    freq_weights=model_df["norm_weight"]
).fit()

print("\n--- Logistic Regression: P(bank account use) ---")
print(logit_model.summary())

or_mobile = np.exp(logit_model.params["v169a"])
print(f"\nOdds ratio for mobile ownership (controlling for urban/rural, education): {or_mobile:.2f}")
print("Interpretation: women who own a mobile phone have "
      f"{or_mobile:.1f}x the odds of using a bank account themselves, "
      "holding residence type and education constant.")

# ---------------------------------------------------------------
# 6. DISTRICT-LEVEL SUMMARY (weighted %s, for the dashboard)
# ---------------------------------------------------------------
model_df["mobile_w"] = model_df["v169a"] * model_df["norm_weight"]
model_df["bank_w"] = model_df["v170"] * model_df["norm_weight"]

district_summary = model_df.groupby("district").agg(
    n_women=("norm_weight", "size"),
    weighted_n=("norm_weight", "sum"),
    mobile_pct=("mobile_w", "sum"),
    bank_pct=("bank_w", "sum"),
).reset_index()

district_summary["mobile_pct"] = district_summary["mobile_pct"] / district_summary["weighted_n"] * 100
district_summary["bank_pct"] = district_summary["bank_pct"] / district_summary["weighted_n"] * 100
district_summary = district_summary.sort_values("mobile_pct")

district_summary.to_csv("clean_maharashtra_demographics.csv", index=False)
print(f"\nDistrict summary saved: {len(district_summary)} districts")
print(district_summary[["district", "mobile_pct", "bank_pct"]].round(1).to_string(index=False))

# ---------------------------------------------------------------
# 7. THE ACTUAL HEADLINE NUMBER (computed, not asserted)
# ---------------------------------------------------------------
low_mobile = district_summary[district_summary["mobile_pct"] < 30]
if len(low_mobile) > 0:
    avg_bank_low = low_mobile["bank_pct"].mean()
    avg_bank_all = district_summary["bank_pct"].mean()
    gap_pct = (1 - avg_bank_low / avg_bank_all) * 100
    print(f"\nDistricts with <30% female mobile ownership: {len(low_mobile)}")
    print(f"Their avg weighted bank-account-use rate: {avg_bank_low:.1f}%")
    print(f"State-wide avg weighted bank-account-use rate: {avg_bank_all:.1f}%")
    print(f"Relative gap: {gap_pct:.1f}%")
else:
    print("\nNo districts fell under the 30% mobile-ownership threshold in this run "
          "-- report the actual lowest-decile districts instead of a fixed threshold.")
    bottom10 = district_summary.head(10)
    print("Bottom 10 districts by mobile ownership:")
    print(bottom10[["district", "mobile_pct", "bank_pct"]].round(1).to_string(index=False))
