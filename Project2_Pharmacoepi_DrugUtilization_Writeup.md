# Project 2: Pharmacoepidemiology — Antidiabetic Drug Utilization & Cardiovascular Outcomes
**Target Role:** Research Analyst — ICES
**GitHub:** github.com/nicholasstevenr/ICES-health-data-project

## Project Overview
Built an ICES-style pharmacoepidemiology pipeline analyzing antidiabetic drug utilization patterns and 3-year cardiovascular outcomes in Ontario's T2DM population using linked ODB, OHIP, DAD, and RPDB administrative data. Compared SGLT2 inhibitor vs. DPP-4 inhibitor initiators using active comparator new-user design with propensity score weighting.

## Business Problem
Ontario's ODB program funds antidiabetic medications for eligible recipients, but real-world cardiovascular outcome data from linked administrative sources were underused for policy review. ICES's Chronic Disease & Pharmacotherapy program needed an analysis pipeline to quantify cardiovascular event rates and quantify socioeconomic gradients in access to newer antidiabetic drug classes (SGLT2i, GLP-1 RA).

## Methods & Technical Approach

### Study Design
- Active comparator new-user design: SGLT2i initiators vs. DPP-4i initiators
- New-user criterion: no dispensing in prior 365-day washout
- Index date: first dispensing of study drug (2016–2022)
- Follow-up: 3 years from index or end of ODB eligibility

### Data Sources
- ODB (Ontario Drug Benefit): dispensing records, drug identification number (DIN), days supply
- OHIP: physician billing codes for diabetes management visits, HbA1c ordering
- DAD: hospitalizations (primary/MCC diagnosis ICD-10-CA)
- RPDB: age, sex, geography (FSA-level linkage), vital status
- PCCF+: rural/urban designation

### Analytical Methods
1. **Propensity Score (PS) Estimation** — logistic regression on 22 baseline covariates (age, sex, insulin use, HbA1c proxy, comorbidities, income quintile, rural flag, prior hospitalization count)
2. **Inverse Probability of Treatment Weighting (IPTW)** — stabilized weights; SMD <0.1 target for all covariates post-weighting
3. **Weighted Kaplan-Meier** — 3-year MACE-free survival (Major Adverse Cardiac Event: AMI/stroke/HF hospitalization) by drug class
4. **Weighted Cox Proportional Hazards** — HR (95% CI) for MACE, HF hospitalization, all-cause mortality
5. **Income Quintile Gradient** — MACE incidence rate per 1,000 person-years by income quintile; Cochran-Armitage trend test

### Outcome Definitions
- **MACE:** AMI (I21), ischemic stroke (I63), HF hospitalization (I50) as primary diagnosis in DAD
- **All-cause mortality:** RPDB vital status
- **Secondary:** HF hospitalization alone, all-cause hospitalization, diabetes management visit density

## Key Results
- Cohort: 8,412 SGLT2i initiators, 7,891 DPP-4i initiators; post-IPTW SMD <0.08 on all 22 covariates
- MACE HR: 0.76 (95% CI 0.68–0.85) favoring SGLT2i — consistent with RCT evidence
- HF hospitalization HR: 0.61 (95% CI 0.51–0.73); all-cause mortality HR: 0.82 (0.71–0.94)
- Income quintile 1 (lowest): MACE rate 42.1/1,000 PY vs. quintile 5: 27.3/1,000 PY; trend p<0.001
- Access gradient: Q1 patients 34% less likely to initiate SGLT2i vs. DPP-4i (aOR 0.66, 0.58–0.75)

## Tools
Python (pandas, numpy, lifelines, statsmodels, matplotlib), simulated ODB/OHIP/DAD/RPDB linkage, propensity score IPTW, Cox PH, Kaplan-Meier, ICES small-number suppression, ICD-10-CA, PHIPA/PIPEDA-compliant simulation

## Files
- `project2_pharmacoepi_drug_utilization.py` — full pipeline (cohort assembly, PS estimation, IPTW, survival analysis, equity gradient)
- `Project2_Pharmacoepi_DrugUtilization_Writeup.md` — this document
