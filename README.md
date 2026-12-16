# Baseline vs. Response Heterogeneity in Dual-Task Gait

Code for the BMI 534 (Machine Learning, Emory University, Fall 2026) final project analyzing baseline ($u_0$) vs. response ($u_1$) heterogeneity and regularized partial pooling in wearable dual-task gait classification.

## Data Sources

Both datasets are publicly available on PhysioNet:
- **Tai Chi Healthy Aging (v1.0.2):** https://doi.org/10.13026/gq9q-rr81
- **Gait in Parkinson's Disease (`gaitpdb`, v1.0.0):** https://doi.org/10.13026/C24H3N

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Pipeline

```bash
# 1. Download data and extract 10-stride window features
mkdir -p data results
curl -sSL https://physionet.org/files/taichidb/1.0.2/TCPCHA_Subjects.csv -o data/TCPCHA_Subjects.csv
python -I scripts/fetch_taichi.py raw_taichi
python -I scripts/gait_features.py raw_taichi data/window_features.csv

python -I scripts/fetch_gaitpdb.py data/gaitpdb
python -I scripts/gaitpdb_features.py data/gaitpdb data/gaitpdb_window_features.csv

# 2. Run main analyses (RQ1, RQ2, boundaries, ablation, cross-visit, prevalence, PD replication)
python -I scripts/hetero.py data/window_features.csv data/TCPCHA_Subjects.csv 200 > results/heterogeneity_output.txt
python -I scripts/rq2_extended.py data/window_features.csv data/TCPCHA_Subjects.csv results/rq2_extended
python -I scripts/classifier_boundaries.py
python -I scripts/failure_and_ablation.py
python -I scripts/cross_visit.py data/window_features.csv data/TCPCHA_Subjects.csv results/cross_visit
python -I scripts/prevalence_real_eval.py
python -I scripts/gaitpdb_validation.py

# 3. Verify leakage, solver convergence, and cohort counts
python -I scripts/verify_all.py

# 4. Generate report figures (PDF + SVG in report/figures/)
python -I scripts/build_report_figures.py
```
