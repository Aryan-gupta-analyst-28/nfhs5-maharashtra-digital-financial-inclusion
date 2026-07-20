# NFHS-5 Maharashtra: Digital Access & Women's Financial Autonomy

**Domain:** Healthcare & Public-Sector Demographics
**Stack:** Python (Pandas, SciPy, statsmodels) → Power BI / Looker Studio
**Files:** `NFHS5_Maharashtra_Digital_Financial_Inclusion.ipynb` (main notebook, Colab-ready), `clean_maharashtra_demographics.csv` (dashboard export)

## Why I chose it
To test whether digital access (mobile phone ownership) predicts women's independent financial participation (using a bank account themselves, not one nominally held for them) across Maharashtra's districts, using the real NFHS-5 survey variable structure.

## The problem
Government initiatives have driven up the number of women *with* bank accounts nationally, but account *ownership* and account *use* are different things. This project isolates whether digital access explains the gap.

## Data provenance — be upfront about this in interviews
NFHS-5 unit-level microdata is restricted-access: it's distributed by the DHS Program only after registering and getting project approval (dhsprogram.com/data/new-user-registration.cfm), not a public CSV download. This project runs on a **synthetic dataset built to match the real NFHS-5 Individual Recode structure** — same variable names (`v024`, `v005`, `v025`, `v106`, `v169a`, `v170`), same missing-value codes (8/98/998/9998), same weight scaling (÷1,000,000). The cleaning, weighting, and statistical methodology are all genuine; only the underlying respondent values are simulated pending real data access. If asked directly, say this plainly — it's a methodology showcase, and claiming otherwise is the fastest way to lose credibility in a follow-up question.

## Method
1. Clean missing/don't-know codes using the actual DHS convention.
2. Scale sample weights correctly (`v005 / 1e6`), then **normalize** them (divide by their mean) before running chi-square — feeding raw DHS-scaled weights into a contingency table inflates the effective sample size and manufactures significance. Normalizing preserves relative weighting without that distortion.
3. Run a weighted chi-square test (mobile ownership × bank account use).
4. Run a logistic regression controlling for urban/rural residence and education, so the finding isn't just a proxy for "lives in a city."
5. Aggregate to district level for a Power BI / Looker Studio-ready CSV.

## Findings (from the executed notebook — reproducible, not asserted)
- Mobile ownership predicts independent bank account use at p < 0.001, individual level.
- Controlling for urban/rural residence and education, mobile-owning women have **~3.5x the odds** of using a bank account themselves.
- District-level correlation between mobile ownership and bank-use rates: **r ≈ 0.81**.
- The four districts with the lowest mobile ownership (~50%) show bank-use rates ~15–17 percentage points below the four highest-mobile-ownership districts (~79%).

## Recommendation
Target mobile-literacy and digital-banking outreach at the lowest-decile districts first — they combine low mobile access with low independent bank usage, so an intervention on one plausibly moves the other.

## Next step
Register with the DHS Program for real NFHS-5 access; swap the synthetic data-loading cell for the real `.DTA`/`.SAV` extract. No other code changes.
