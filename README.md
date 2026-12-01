# Red Wine Quality: Removing Duplicate Leakage and Reframing Quality as a Screening Problem

Course report project. Data: Red Wine Quality (Cortez et al., 2009), from Kaggle / the UCI Machine Learning Repository (CC BY 4.0).

## Folder layout

```
Course_report_wine_quality/
├── data/
│   └── winequality-red.csv
├── scripts/
│   ├── common.py                           shared paths and saving helpers
│   ├── step0_explore_data.py               shape, duplicates, class counts, correlations
│   ├── step1_replicate_and_fix_leakage.py  Kaggle notebook's 5 models, with vs without duplicates
│   ├── step2_good_wine_models.py           good (quality >= 7) vs not good: AUC, precision, recall
│   └── step3_explain_good_wine.py          which properties make a wine good
├── outputs/        created automatically: one folder per step with csv/, charts/ and an .xlsx
├── run_all.py      runs all four steps in order
├── requirements.txt
└── README.md
```

## Setup (PowerShell, once)

```powershell
cd C:\Users\USER\Desktop\LECTURES\ML\Course_report_wine_quality
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` first, then activate again.

## Run

```powershell
python run_all.py
```

Or one step at a time:

```powershell
python scripts\step0_explore_data.py
python scripts\step1_replicate_and_fix_leakage.py
python scripts\step2_good_wine_models.py
python scripts\step3_explain_good_wine.py
```

## Citation

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4):547-553, 2009.
