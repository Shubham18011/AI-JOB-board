# Tech Job Market Intelligence & Salary Predictor

A reproducible data science portfolio project for exploring technology hiring
trends and estimating annual salary from job-posting attributes. The project is
designed to use a real-world postings dataset with job title, location, work
mode, experience, skills or description text, and disclosed salary.

> **Project status:** The initial scaffold, preprocessing helpers, and skill
> extraction module are in place. The dataset, EDA notebook, trained models,
> SHAP explanations, and Streamlit app are planned next. No model results are
> reported until those components have been implemented and evaluated.

## Project goals

- Identify skills and role patterns that appear in technology job postings.
- Compare an interpretable linear salary baseline with an XGBoost regressor.
- Evaluate models with RMSE, MAE, and R-squared using cross-validation and a held-out
  test set.
- Explain model predictions using SHAP, and explore market patterns in an
  interactive Streamlit application.
- Keep data preparation and model fitting reproducible and free from
  train/test leakage.

## Repository layout

```text
data/
  raw/                 # Local source data; ignored by Git except sample_jobs.csv
  processed/           # Generated cleaned data; ignored by Git
notebooks/
  01_eda_and_skill_trends.ipynb  # Planned
src/
  preprocess.py        # Available: text and salary preprocessing helpers
  skill_extractor.py   # Available: curated regex and TF-IDF skill extraction
  data_audit.py        # Available: reproducible dataset audit and quality summary
  train.py             # Planned
  explain.py           # Planned
app.py                 # Planned
models/                # Generated model artifacts; ignored by Git
images/                # Exported plots for project documentation
requirements.txt
README.md
```

## Data

The working dataset is the
[Indian Tech Job Market 2026 | 23K+ Records](https://www.kaggle.com/datasets/shree0910/india-tech-job-market-2026-23k-records)
dataset by **Shreyash Gade**. Its CSV is downloaded locally to
`data/raw/indian_tech_jobs_2026.csv` and is intentionally ignored by Git.

The Kaggle listing specifies **CC BY-SA 4.0**. Attribute the creator and dataset
when sharing analyses or adaptations, include the license, and follow its
share-alike terms. The listing describes 23,201 Naukri.com postings across
Indian technology roles and reports a scrape date of **June 10, 2025**; despite
the dataset title, it is not a live 2026 job-market feed.

The downloaded file contains 23,201 rows and 32 columns, including
`job_title`, `location`, `primary_city`, `work_mode`, `experience_tier`,
`skills_required`, `job_description`, `salary_disclosed`, and
`salary_midpoint_lpa`. In the inspected copy, 2,768 rows are flagged as salary
disclosed, but two of those have a zero midpoint. Salary modeling should
therefore use only rows where `salary_disclosed` is true and
`salary_midpoint_lpa` is greater than zero, leaving 2,766 usable target rows.
Salary is reported in **Indian lakh per annum (LPA)**; do not combine it with
salary data in another currency or unit without a documented conversion.

`salary_midpoint_lpa` is supplied by the dataset and should be checked against
the raw salary fields before treating it as ground truth. Avoid using columns
derived from salary, such as `salary_tier`, as model inputs. Raw data is
excluded from Git to avoid committing the full dataset; only an intentionally
small `data/raw/sample_jobs.csv` may be tracked.

## Setup

Python 3.10 or newer is required. From the repository root in Windows
PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the Python launcher is unavailable but `python` is on PATH, use
`python -m venv .venv` instead. You can run commands with the virtual
environment's interpreter directly; activation is optional.

## Available preprocessing helpers

[`src/preprocess.py`](src/preprocess.py) currently provides:

- `clean_text(value)`: decodes HTML entities, removes HTML tags, normalizes
  Unicode and whitespace, and lowercases text.
- `parse_salary_midpoint(value)`: parses a salary or two-endpoint range into an
  annualized numeric midpoint. LPA/lakh and crore amounts are treated as INR;
  explicit monthly amounts are annualized. Unqualified values are assumed to
  already be annual and remain in the source currency.
- `filter_salary_outliers(data, salary_column, lower_quantile=0.01,
  upper_quantile=0.99)`: drops missing/non-numeric salaries and returns rows
  within the requested quantile bounds.

Example:

```python
import pandas as pd

from src.preprocess import clean_text, filter_salary_outliers, parse_salary_midpoint

jobs = pd.read_csv("data/raw/tech_job_postings.csv")
jobs["salary_annual"] = jobs["salary"].map(parse_salary_midpoint)

for column in ("job_title", "location", "work_mode", "experience_level", "skills", "description"):
    if column in jobs.columns:
        jobs[column] = jobs[column].map(clean_text)

jobs = filter_salary_outliers(jobs, "salary_annual")
jobs.to_csv("data/processed/jobs_clean.csv", index=False)
```

## Available skill extraction helpers

[`src/skill_extractor.py`](src/skill_extractor.py) combines curated regular
expression matching with TF-IDF ranking:

- `extract_skills(text)` finds canonical skills and common aliases such as
  `k8s`/Kubernetes and `sklearn`/scikit-learn.
- `skills_to_frame(texts)` creates a boolean feature table for a collection of
  job descriptions or skills fields.
- `make_tfidf_vectorizer()` creates a configurable scikit-learn TF-IDF
  vectorizer.
- `extract_tfidf_terms(texts, vectorizer)` ranks learned terms per posting;
  `extract_tfidf_skills(...)` ranks recognized skill terms.

To prevent vocabulary leakage, split the data first and fit TF-IDF only on the
training text. Transform validation/test text with that already-fitted
vectorizer. When building the model pipeline, fit TF-IDF inside the training
pipeline rather than fitting it on the complete dataset.

```python
from src.skill_extractor import (
    extract_skills,
    extract_tfidf_skills,
    make_tfidf_vectorizer,
    skills_to_frame,
)

print(extract_skills("Python, AWS, and Kubernetes experience required"))
skill_features = skills_to_frame(jobs["description"].fillna(""))

# After splitting: fit only on training documents, then transform held-out data.
vectorizer = make_tfidf_vectorizer()
vectorizer.fit(train_jobs["description"].fillna(""))
train_skill_terms = extract_tfidf_skills(
    train_jobs["description"].fillna(""), vectorizer
)
test_skill_terms = extract_tfidf_skills(
    test_jobs["description"].fillna(""), vectorizer
)
```

Run the helpers from the project root. For a quick installation check:

```powershell
.\.venv\Scripts\python.exe -c "from src.preprocess import clean_text, parse_salary_midpoint; print(clean_text('<b>Python</b>')); print(parse_salary_midpoint('8-12 LPA'))"
```

## Reproducible data audit

The dataset audit reports row and column counts, missing recommended columns,
missing values, duplicate rows, and the number of usable disclosed salaries:

```powershell
.\.venv\Scripts\python.exe src\data_audit.py data\raw\indian_tech_jobs_2026.csv
```

The tracked `data/raw/sample_jobs.csv` demonstrates the accepted project shape
without including or redistributing the full Kaggle dataset.

## Planned modeling and app workflow

1. **EDA and skill trends:** inspect data quality, salary distributions, roles,
   cities, work modes, experience levels, and frequently requested skills.
2. **Skill extraction:** combine curated NLP/regex matching with TF-IDF features
   from posting text.
3. **Salary prediction:** split the data before fitting preprocessing. Fit
   imputation, scaling, categorical encoders, and text vectorizers only inside
   scikit-learn Pipelines and a `ColumnTransformer`. Compare a Ridge/linear
   baseline with XGBoost using five-fold cross-validation and a separate test
   set; record RMSE, MAE, and R².
4. **Role archetypes:** use K-Means to group similar role profiles and describe
   the resulting clusters.
5. **Interpretability and exploration:** use SHAP TreeExplainer for global and
   individual salary drivers. The planned Streamlit app will include a Salary
   Predictor tab and a Market Explorer tab with interactive Plotly charts.

All planned training and evaluation steps will use a fixed `random_state=42`.
Model scores and interpretation should only be added after training on a
documented dataset and validating the results.

## Responsible use

Salary estimates are exploratory estimates based on the selected dataset, its
coverage, and disclosed compensation. They are not compensation guarantees or
employment advice. Job-posting data can be incomplete, biased, duplicated, or
out of date; document filtering choices and limitations when presenting
results.
