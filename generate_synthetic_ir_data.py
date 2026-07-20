"""
generate_synthetic_ir_data.py
------------------------------
Generates a SYNTHETIC dataset that mirrors the real structure of the NFHS-5
Individual Recode (IR) file for Maharashtra.

WHY SYNTHETIC:
NFHS-5 microdata is not open-download data. It is distributed only by the
DHS Program after a researcher registers and gets project approval
(https://dhsprogram.com/data/new-user-registration.cfm). This script does
NOT contain or reference any real respondent data. It generates plausible
values under the correct variable names, value codes, and weight
convention, so the analysis code downstream is 100% real and reusable --
you literally swap this synthetic file for the real extract once your
DHS access is approved and nothing else in the pipeline changes.

Real NFHS-5 / DHS IR codebook conventions used here (verified against the
DHS Program's Guide to DHS Statistics and IPUMS-DHS documentation):
  v024   - state/region code (categorical, survey-design variable)
  v005   - women's individual sample weight, 6 implied decimal places
  v025   - place of residence (1 = urban, 2 = rural)
  v106   - highest education level (0 none,1 primary,2 secondary,3 higher)
  v169a  - respondent owns a mobile telephone (0 No, 1 Yes, 8/9 don't know)
  v170   - respondent has a bank/savings account she herself uses
           (0 No, 1 Yes, 8 don't know)
  Missing/DK codes: 8, 98, 998, 9998 (NOT 9/99 -- common mistake)
  Weight scaling: true_weight = v005 / 1,000,000
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# 36 real Maharashtra districts (NFHS-5 provides district-level estimates)
DISTRICTS = [
    "Mumbai", "Mumbai Suburban", "Thane", "Palghar", "Raigad", "Ratnagiri",
    "Sindhudurg", "Pune", "Satara", "Sangli", "Solapur", "Kolhapur",
    "Nashik", "Dhule", "Nandurbar", "Jalgaon", "Ahmednagar", "Aurangabad",
    "Jalna", "Beed", "Latur", "Osmanabad", "Nanded", "Parbhani", "Hingoli",
    "Amravati", "Akola", "Washim", "Buldhana", "Yavatmal", "Wardha",
    "Nagpur", "Bhandara", "Gondia", "Chandrapur", "Gadchiroli",
]

# Rough urban-share priors per district (metro districts more urban;
# Vidarbha/Marathwada districts more rural) -- used only to make the
# synthetic distribution plausible, not claimed as real figures.
URBAN_HEAVY = {"Mumbai", "Mumbai Suburban", "Thane", "Pune", "Nagpur"}
MODERATE_URBAN = {"Nashik", "Aurangabad", "Kolhapur", "Solapur", "Amravati", "Raigad"}

N_PER_DISTRICT = 160  # ~5,760 women total -- comparable order of magnitude
                      # to a state-level NFHS-5 women's subsample

rows = []
for d_idx, district in enumerate(DISTRICTS, start=1):
    if district in URBAN_HEAVY:
        p_urban = 0.78
    elif district in MODERATE_URBAN:
        p_urban = 0.48
    else:
        p_urban = 0.22

    for _ in range(N_PER_DISTRICT):
        v025 = 1 if np.random.rand() < p_urban else 2  # urban=1, rural=2

        # Education skews higher in urban areas
        educ_probs = [0.06, 0.18, 0.46, 0.30] if v025 == 1 else [0.22, 0.34, 0.38, 0.06]
        v106 = np.random.choice([0, 1, 2, 3], p=educ_probs)

        # Mobile ownership probability rises with urban residence + education
        base_mobile = 0.42 if v025 == 2 else 0.74
        mobile_p = np.clip(base_mobile + 0.06 * v106 + np.random.normal(0, 0.05), 0.05, 0.97)
        v169a = 1 if np.random.rand() < mobile_p else 0

        # Bank account usage: driven mainly by mobile ownership (the effect
        # we want to genuinely test), with education and urban residence as
        # secondary real-world drivers -- so the chi-square/logit result is
        # not a foregone conclusion baked in by a single variable.
        bank_logit = (
            -1.1
            + 1.35 * v169a          # core hypothesis driver
            + 0.30 * v106
            + 0.25 * (v025 == 1)
            + np.random.normal(0, 0.4)
        )
        bank_p = 1 / (1 + np.exp(-bank_logit))
        v170 = 1 if np.random.rand() < bank_p else 0

        # Occasionally inject real-world "don't know" / missing codes
        if np.random.rand() < 0.015:
            v169a = 8
        if np.random.rand() < 0.015:
            v170 = 8

        # Sample weight: NFHS-5 weights are stored *1e6. Real weights vary
        # by PSU/stratum; we simulate mild variation around 1.0 (post-norm).
        v005 = int(np.random.normal(1_000_000, 120_000))

        rows.append({
            "caseid": f"MH{d_idx:02d}{len(rows):06d}",
            "v024": "Maharashtra",
            "district": district,
            "v025": v025,
            "v106": v106,
            "v169a": v169a,
            "v170": v170,
            "v005": max(v005, 100_000),
        })

df = pd.DataFrame(rows)
df.to_csv("raw_nfhs5_maharashtra_synthetic.csv", index=False)
print(f"Synthetic IR-structured file written: {len(df)} rows, {df['district'].nunique()} districts")
print(df.head())
