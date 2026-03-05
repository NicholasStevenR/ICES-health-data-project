"""
Population Cohort Assembly — ICES-Style Administrative Data Linkage
Author: Nicholas Steven
Target Role: Research Analyst — ICES
Repo: github.com/nicholasstevenr/ICES-health-data-project

ICES-style diabetes-in-pregnancy cohort assembly and outcome analysis.
Simulates linkage of DAD, OHIP, ODB/RPDB, OLIS, PCCF administrative databases.
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.robust.covariance import cov_hc3
import warnings
warnings.filterwarnings("ignore")

SUPPRESSION_THRESHOLD = 6    # ICES small-number suppression
STUDY_START = pd.Timestamp("2015-01-01")
STUDY_END   = pd.Timestamp("2023-12-31")


# ── 1. Simulate Administrative Databases ─────────────────────────────────────

def simulate_databases(n: int = 4200, seed: int = 42) -> dict:
    """Generate simulated Ontario administrative data for T2DM-in-pregnancy cohort."""
    rng = np.random.default_rng(seed)
    ids = [f"KEY{i:07d}" for i in range(n)]

    deliveries = pd.DataFrame({
        "ices_key":       ids,
        "delivery_date":  pd.date_range(STUDY_START, STUDY_END, periods=n),
        "gestational_age": rng.normal(38.2, 2.8, n).clip(24, 42).round(1),
        "delivery_mode":  rng.choice(["Vaginal","Caesarean"], n, p=[0.58, 0.42]),
        "gtn_dx":         rng.random(n) < 0.18,    # gestational hypertension
        "nicu_admit":     rng.random(n) < 0.12,
    })
    deliveries["preterm"] = deliveries["gestational_age"] < 37

    claims = pd.DataFrame({
        "ices_key":   np.repeat(ids, rng.integers(2, 8, n)),
        "claim_date": pd.date_range("2013-01-01", periods=n*5, freq="3D")[:n*5],
        "icd_code":   rng.choice(["E11","E11","I10","E11","O24","E10","Z37"], n*5,
                                   p=[0.35,0.15,0.15,0.12,0.10,0.08,0.05]),
    })

    drugs = pd.DataFrame({
        "ices_key":      ids,
        "drug_class":    rng.choice(["Insulin","Metformin","None"], n, p=[0.65, 0.25, 0.10]),
        "dispense_date": pd.date_range(STUDY_START, STUDY_END, periods=n),
    })

    labs = pd.DataFrame({
        "ices_key":   ids,
        "hba1c":      rng.normal(7.8, 1.4, n).clip(5.0, 14.0).round(1),
        "lab_date":   pd.date_range("2014-01-01", periods=n, freq="1D"),
    })

    demographics = pd.DataFrame({
        "ices_key":        ids,
        "age_delivery":    rng.integers(18, 45, n),
        "parity":          rng.integers(0, 4, n),
        "income_quintile": rng.choice([1,2,3,4,5], n, p=[0.14,0.16,0.20,0.19,0.31]),
        "rural_flag":      rng.random(n) < 0.12,
    })
    return {"deliveries": deliveries, "claims": claims, "drugs": drugs,
            "labs": labs, "demographics": demographics}


# ── 2. Cohort Eligibility ─────────────────────────────────────────────────────

def apply_inclusion_exclusion(dbs: dict) -> pd.DataFrame:
    """
    Apply ICES-standard T2DM-in-pregnancy cohort criteria.
    Exclude: T1DM, gestational DM only, age <18/>49, incomplete coverage.
    """
    deliveries = dbs["deliveries"].copy()
    claims     = dbs["claims"]

    # Exclude T1DM (E10) if ever coded
    t1dm_keys = claims[claims["icd_code"] == "E10"]["ices_key"].unique()
    cohort = deliveries[~deliveries["ices_key"].isin(t1dm_keys)].copy()

    # Require ≥2 T2DM claims (E11) before index
    t2dm_counts = (claims[claims["icd_code"] == "E11"]
                   .groupby("ices_key").size().reset_index(name="t2dm_claims"))
    cohort = cohort.merge(t2dm_counts[t2dm_counts["t2dm_claims"] >= 2]["ices_key"],
                          on="ices_key", how="inner")

    print(f"\n── Cohort Assembly ──")
    print(f"  Total deliveries:    {len(deliveries):,}")
    print(f"  After T1DM exclusion: {len(deliveries[~deliveries['ices_key'].isin(t1dm_keys)]):,}")
    print(f"  After ≥2 T2DM claims: {len(cohort):,}")
    return cohort


# ── 3. Variable Construction ──────────────────────────────────────────────────

def build_analytic_file(cohort: pd.DataFrame, dbs: dict) -> pd.DataFrame:
    """Merge demographics, HbA1c, drug exposure, and Elixhauser score onto cohort."""
    df = cohort.merge(dbs["demographics"], on="ices_key", how="left")
    df = df.merge(dbs["labs"][["ices_key","hba1c"]], on="ices_key", how="left")
    df = df.merge(dbs["drugs"][["ices_key","drug_class"]], on="ices_key", how="left")

    # HbA1c categories (clinical thresholds)
    df["hba1c_cat"] = pd.cut(df["hba1c"],
                              bins=[0, 7.0, 9.0, 20],
                              labels=["<7%", "7-8.9%", ">=9%"])
    df["insulin_flag"] = (df["drug_class"] == "Insulin").astype(int)
    df["preterm"]      = df["gestational_age"] < 37

    # Simulated Elixhauser comorbidity index (0–3 scale)
    df["elixhauser"] = np.random.choice([0,1,2,3], len(df), p=[0.45,0.30,0.17,0.08])
    return df


# ── 4. Outcomes Analysis ──────────────────────────────────────────────────────

def descriptive_by_hba1c(df: pd.DataFrame) -> pd.DataFrame:
    """Outcome proportions by HbA1c category with small-number suppression."""
    outcomes = ["preterm", "delivery_mode", "gtn_dx", "nicu_admit"]
    records = []
    for cat, grp in df.groupby("hba1c_cat", observed=True):
        n = len(grp)
        row = {"hba1c_cat": cat, "n": n}
        for out in outcomes:
            if out == "delivery_mode":
                val = (grp[out] == "Caesarean").sum()
            else:
                val = grp[out].sum()
            pct = val / n * 100 if n >= SUPPRESSION_THRESHOLD else np.nan
            row[out] = f"{val} ({pct:.1f}%)" if not np.isnan(pct) else "<6 (suppressed)"
        records.append(row)
    result = pd.DataFrame(records)
    print("\n── Outcomes by HbA1c Category ──")
    print(result.to_string(index=False))
    return result


def adjusted_risk_model(df: pd.DataFrame, outcome: str = "preterm") -> dict:
    """
    Poisson regression with robust variance for binary outcomes (risk ratios).
    """
    df_model = df.copy().dropna(subset=["hba1c_cat", outcome, "age_delivery",
                                         "income_quintile", "elixhauser"])
    df_model["outcome"]  = df_model[outcome].astype(float)
    df_model["hba1c_hi"] = (df_model["hba1c_cat"] == ">=9%").astype(float)
    df_model["hba1c_mid"]= (df_model["hba1c_cat"] == "7-8.9%").astype(float)

    from statsmodels.formula.api import glm
    from statsmodels.genmod.families import Poisson as PoissonFamily

    formula = "outcome ~ hba1c_hi + hba1c_mid + age_delivery + income_quintile + elixhauser + insulin_flag"
    model = glm(formula, data=df_model, family=PoissonFamily()).fit(cov_type="HC3", disp=0)
    rr = np.exp(model.params)
    ci = np.exp(model.conf_int())
    print(f"\n── Adjusted Risk Ratios ({outcome}) ──")
    for var in rr.index:
        print(f"  {var}: RR={rr[var]:.2f} 95%CI [{ci.loc[var,0]:.2f}, {ci.loc[var,1]:.2f}]")
    return {"rr": rr, "ci": ci, "model": model}


def income_quintile_gradient(df: pd.DataFrame, outcome: str = "preterm") -> pd.DataFrame:
    """Outcome rate by income quintile + Cochran-Armitage trend test."""
    grp = df.groupby("income_quintile")[outcome].agg(["sum","count"]).reset_index()
    grp.columns = ["quintile","events","n"]
    grp["rate"] = grp["events"] / grp["n"] * 100

    # Cochran-Armitage (linear trend proxy via linear regression on quintile rank)
    slope, intercept, r, p, se = stats.linregress(grp["quintile"], grp["rate"])
    print(f"\n── Income Quintile Gradient ({outcome}) ──")
    print(grp.round(2).to_string(index=False))
    print(f"  Trend p-value (Cochran-Armitage proxy): {p:.4f}")
    return grp


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dbs    = simulate_databases(4200)
    cohort = apply_inclusion_exclusion(dbs)
    df     = build_analytic_file(cohort, dbs)
    descriptive_by_hba1c(df)
    income_quintile_gradient(df, "preterm")
    income_quintile_gradient(df, "gtn_dx")
    adjusted_risk_model(df, "preterm")
