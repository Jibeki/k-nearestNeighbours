# k-nearestNeighbours
# kNN Job Recommender: Term Paper Code

> **Template note:** Everything in `<ANGLE BRACKETS>` or marked **TODO** is a placeholder.
> Replace it once the code and data exist, and delete this note before submitting.

Code for the term paper **"<PAPER TITLE>"** in the course *Understanding Data vs. Machine Training*
(CHAI Institute, University of Hamburg, Winter Term 2026/27).

**Author:** <YOUR NAME> (Student ID: <STUDENT ID>)

---

## 1. Overview

This project builds a **k-nearest-neighbour (kNN) recommender** that suggests the next job
for a given `userId` in a career-orientation app. It uses the course dataset of app events
and user–job reactions.

The recommender handles three kinds of users:

| User group | Definition (TODO: set thresholds) | Strategy |
|---|---|---|
| New (cold start) | 0 interactions | <e.g. popularity-based fallback> |
| Few interactions | 1 to `<N>` interactions | <e.g. kNN blended with popularity> |
| Many interactions | more than `<N>` interactions | <e.g. pure user-based kNN> |

Performance is evaluated with a train/test split and k-fold cross-validation, using
<METRICS, e.g. Precision@K, Recall@K, Hit Rate@K>.

---

## 2. Folder structure

```
<project-root>/
├── README.md               this file
├── requirements.txt        Python dependencies
├── data/
│   └── raw/                put the course CSVs here (not included in the zip)
├── src/
│   ├── <load_data.py>      loading and cleaning the CSVs
│   ├── <explore.py>        data exploration and summary plots
│   ├── <knn_model.py>      similarity computation and kNN recommender
│   └── <evaluate.py>       train/test split, cross-validation, metrics
├── notebooks/              optional: <exploration.ipynb>
├── results/
│   ├── figures/            plots used in the paper
│   └── tables/             metric tables (CSV)
└── paper/                  LaTeX sources (main.tex, literature.bib, res/)
```

TODO: update file names once the scripts are written.

---

## 3. Requirements and setup

- **Python:** <3.11> (tested on <OS>)
- **Packages** (see `requirements.txt`):

```
pandas
numpy
scikit-learn
matplotlib
```

TODO: pin exact versions before submitting, e.g. with `pip freeze > requirements.txt`.

Setup:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4. Data

The data is the course dataset from Min-Moodle and is **not redistributed** with this code.

1. Download the two CSV files from Min-Moodle.
2. Place them in `data/raw/`:
   - `<EVENTS_FILE>.csv`: event-based data (one row per app event)
   - `<USERS_FILE>.csv`: user-based data (one row per user, one column per job with `1`, `0` or `NULL`)
3. TODO: note any renaming or preprocessing needed (for example, how `NULL` is treated).

---

## 5. How to reproduce the results

Run every command from the project root. Each step writes its outputs to `results/`.

**Step 1: Data exploration**

```bash
python src/<explore.py>
```

Produces summary statistics and plots (number of users and jobs, interactions per user,
sparsity of the user–job matrix).

**Step 2: Train the kNN model**

```bash
python src/<knn_model.py> --k <K> --similarity <cosine|jaccard|pearson>
```

Builds the user–job matrix and computes neighbours. TODO: list the actual arguments.

**Step 3: Evaluate**

```bash
python src/<evaluate.py> --folds <5> --seed <42>
```

Runs the train/test split and cross-validation for each user group and saves the metric tables
and plots.

**Optional: recommend for one user**

```bash
python src/<knn_model.py> --user <USER_ID> --top <5>
```

**Randomness:** all random steps use the fixed seed `<42>` so the numbers in the paper can be reproduced exactly.

**Runtime:** about <X minutes> on <MACHINE>.

---

## 6. Expected outputs

| File | Content | Used in paper |
|---|---|---|
| `results/figures/<interactions_per_user.png>` | Distribution of interactions per user | Section <3, Data> |
| `results/figures/<k_vs_metric.png>` | Effect of `k` on accuracy | Section <5, Results> |
| `results/tables/<cv_results.csv>` | Cross-validation metrics (mean ± std) per user group | Table <2> |
| `results/tables/<baseline_comparison.csv>` | kNN vs. popularity baseline | Table <3> |

TODO: fill in once the outputs exist.

---

## 7. Mapping to the paper

| Paper section | Code |
|---|---|
| <3> Dataset and exploration | `src/<explore.py>` |
| <4> Method (similarity, choice of k, cold start) | `src/<knn_model.py>` |
| <5> Evaluation and results | `src/<evaluate.py>` |
| <6> Discussion | uses outputs in `results/` |

---

## 8. Use of generative AI

TODO: describe honestly which AI tools were used and for what (for example, drafting this
README template, explaining concepts, debugging code). This must match the
*Declaration of Generative AI Usage* section in the paper.

---

## 9. References

The methods are described and cited in the paper. See `paper/literature.bib`.
