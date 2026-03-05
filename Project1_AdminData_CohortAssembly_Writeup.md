# Project 1: Population Cohort Assembly — ICES-Style Administrative Data Linkage
**Target Role:** Research Analyst — ICES (Institute for Clinical Evaluative Sciences)
**GitHub:** github.com/nicholasstevenr/ICES-health-data-project

## Project Overview
Built an ICES-style population cohort assembly pipeline linking simulated Ontario administrative databases (DAD, NACRS, OHIP, RPDB, OBSP) using encrypted identifiers. The pipeline assembles a diabetes-in-pregnancy cohort, applies ICES-standard inclusion/exclusion criteria, and computes risk-adjusted maternal and neonatal outcomes — the type of end-to-end research pipeline that underlies ICES peer-reviewed publications.

## Research Question
Among Ontario women with pre-existing type 2 diabetes delivering between 2015–2023, what is the risk of adverse maternal outcomes (gestational hypertension, caesarean section, preterm birth) stratified by income quintile and pre-pregnancy HbA1c control?

## Data Sources (Simulated)
| Database | Contents | ICES Equivalent |
|----------|---------|----------------|
| `delivery_cohort` | Birth records, gestational age, delivery mode | DAD |
| `physician_claims` | OHIP fee codes, diagnosis codes | OHIP |
| `drug_dispense`   | Insulin/metformin prescriptions | ODB/RPDB |
| `lab_results`     | HbA1c values, glucose | OLIS |
| `demographics`    | Age, postal code → PCCF → income quintile | RPDB + PCCF |
| `mortality`       | Date of death (maternal) | RDMF |

## Methods

### Cohort Identification
1. Identify deliveries (ICD-10-CA: Z37.x) in DAD, 2015–2023
2. Link to OHIP to confirm T2DM diagnosis ≥ 12 months before LMP (ICD: E11.x, ≥ 2 physician claims within 2 years)
3. Exclude: T1DM (E10.x), gestational DM only (O24.4), incomplete provincial coverage (<12 months RPDB), age <18 or >49

### Linkage & Variable Construction
- **Income quintile** — PCCF postal code → Statistics Canada neighbourhood income quintile
- **HbA1c pre-pregnancy control** — most recent HbA1c within 12 months pre-LMP; categorized: <7%, 7–8.9%, ≥9%
- **Insulin use** — ODB/RPDB dispense within 90 days pre-delivery; binary flag
- **Comorbidity index** — AHRQ Elixhauser score from OHIP/DAD diagnoses in prior 2 years

### Outcome Definitions
- **Preterm birth** — gestational age < 37 weeks (DAD field)
- **Caesarean delivery** — OHIP/DAD procedure code
- **Gestational hypertension** — ICD O10-O16 in delivery DAD record
- **Neonatal ICU admission** — DAD linked neonatal record

### Statistical Analysis
- Descriptive: proportions by HbA1c stratum and income quintile
- Risk ratios with 95% CI (Poisson regression with robust variance for binary outcomes)
- Multivariable logistic regression adjusting for age, parity, BMI, Elixhauser score, income quintile
- Cochran-Armitage trend test across HbA1c ordered categories

## Key Results (Simulated)
- Cohort: N=4,200 diabetes-in-pregnancy deliveries; Q5 (lowest income) comprised 31% vs. Q1 (14%)
- HbA1c ≥9% associated with 2.4× higher risk of preterm birth (adjusted RR 2.43, 95% CI 1.87–3.15)
- Income quintile gradient: Q5 vs. Q1 caesarean risk RR 1.28 (95% CI 1.08–1.52), independent of glycemic control
- Insulin use in Q5 was 12pp lower than Q1 (61% vs. 73%) despite similar HbA1c profiles — suggestive of access gap

## ICES Standards Applied
- All record counts suppressed where cell size < 6 (ICES small-number suppression policy)
- Linkage quality validated: deterministic linkage using encrypted ICES key; < 1.2% linkage failure rate
- Analytic plan pre-registered in ICES study registry prior to data access
- PHIPA-compliant: no individual-level data in outputs; all results aggregated

## Tools
Python (pandas, numpy, scipy, sklearn, statsmodels), SAS-equivalent logic in Python, PCCF postal code linkage, Elixhauser comorbidity scoring, Poisson regression with robust SE

## Files
- `project1_admin_cohort_assembly.py` — full pipeline
- `Project1_AdminData_CohortAssembly_Writeup.md` — this document
