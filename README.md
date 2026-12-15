# When Does a Tabular Foundation Model Help Early Dropout Warning?

Code for the paper *"When Does a Tabular Foundation Model Help Early Dropout Warning? A Training-Size × Prediction-Time Study of TabPFN versus Classical Machine Learning"*.

**Research question.** Universities that want an early-warning system often have records for only a few hundred students. We ask whether the tabular foundation model **TabPFN** detects students at risk of dropping out better than tuned classical models (logistic regression, KNN, SVM, decision tree, random forest, AdaBoost, gradient boosting), and how the answer changes with **(a) the number of training students** (50 → all 3,318) and **(b) the moment of prediction**: at enrollment, after semester 1, or after semester 2.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdulrahmanSulaiman11/student-dropout-tabpfn/blob/main/run_on_colab.ipynb)

## Data

*Predict Students' Dropout and Academic Success*, UCI Machine Learning Repository, dataset id **697** (Realinho et al., *Data* 7(11):146, 2022), licence CC BY 4.0.
<https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>

- 4,424 undergraduate students of a Portuguese polytechnic, 36 features, outcome ∈ {Dropout, Enrolled, Graduate}.
- **Task:** binary early warning, Dropout (1, 32.1%) vs. Graduate/Enrolled (0).
- The data is downloaded automatically with `ucimlrepo` and cached in `data/data.csv`. To use a manual download instead, save the UCI `data.csv` (`;`-separated) to `data/data.csv`.

| Stage | Features | When available |
|---|---|---|
| S0_enrollment | 24 demographic, socio-economic, admission and macro-economic features | at enrollment |
| S1_semester1 | S0 + 6 first-semester curricular-unit features (30) | end of semester 1 |
| S2_semester2 | S1 + 6 second-semester features (36) | end of semester 2 |

## Experimental protocol (no leakage)

For each of **10 repetitions** (seed = repetition index 0–9):

1. Stratified split: 75% training pool (3,318) / 25% held-out test set (1,106).
2. For each training size *n* ∈ {50, 100, 250, 500, 1000, 2000, all}: stratified subsample of *n* students from the pool.
3. Each model is fitted on the subsample only. Preprocessing (one-hot encoding of nominal codes, standardisation) is inside a scikit-learn `Pipeline`, and hyper-parameters are tuned by `GridSearchCV` with an **inner stratified 3-fold CV on the training subsample** (ROC-AUC). TabPFN uses its default configuration (no tuning).
4. Evaluation on the untouched test set: ROC-AUC, F1 (dropout class), balanced accuracy, Brier score, expected calibration error (ECE), fit time.

Results are reported as **mean ± SD over the 10 repetitions**. TabPFN is compared with the best classical model in each setting with a Wilcoxon signed-rank test (Holm-corrected), and all models are ranked with a Friedman test.

## How to reproduce

### Option A: Google Colab (recommended, free GPU)
Click the *Open in Colab* badge, choose `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all` (~45–60 min). `results.zip` is downloaded at the end.

### Option B: local machine
```bash
git clone https://github.com/AbdulrahmanSulaiman11/student-dropout-tabpfn.git
cd student-dropout-tabpfn
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch                                     # see pytorch.org for your GPU/CPU
pip install -r requirements.txt
python src/run_experiments.py --quick    # 5-minute smoke test (2 repetitions, 3 sizes)
python src/run_experiments.py            # full experiment
python src/analyze.py                    # tables, statistics, figures
```
A GPU is strongly recommended for TabPFN. An interrupted run resumes automatically from `results/raw_results.csv`.

## Repository structure
```
├── run_on_colab.ipynb        one-click Colab runner
├── requirements.txt          pinned versions
├── src/
│   ├── data.py               loading, binary target, feature stages
│   ├── models.py             model zoo + hyper-parameter grids
│   ├── run_experiments.py    main experiment (repetitions × sizes × stages × models)
│   └── analyze.py            mean ± SD tables, Wilcoxon/Friedman tests, figures
└── results/                  generated: raw_results.csv, summary tables, figures, environment.txt
```

## Outputs (`results/`)
| File | Content |
|---|---|
| `raw_results.csv` | one row per repetition × size × stage × model |
| `summary_mean_sd.csv` | mean and SD of every metric |
| `table_<metric>_<stage>.md` | paper tables (mean ± SD, best in bold) |
| `significance_tabpfn.csv` | TabPFN vs. best classical model, Wilcoxon + Holm |
| `average_ranks.csv` | average ranks + Friedman test |
| `fig1`–`fig4` | learning curves (ROC-AUC, F1), Brier score, TabPFN gain heatmap |
| `environment.txt` | exact library versions and GPU used |

## Reproducibility
- Fixed seeds: data splits, subsamples, models and PyTorch all use the repetition index (0–9).
- Library versions are pinned in `requirements.txt`; the versions actually used are written to `results/environment.txt`.
- TabPFN on GPU may show tiny numerical differences across GPU types; classical models are deterministic.

## Licence and citation
Code: MIT. Data: CC BY 4.0 (Realinho et al., 2022). TabPFN v2 weights: Prior Labs License.
