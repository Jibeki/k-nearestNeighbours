# kNN Job recommendation project
## How to run

Requires Python 3.9 or newer. Run all commands from the project folder.

1. Create and activate a virtual environment

```
python3 -m venv .venv
source .venv/bin/activate
```
On Windows: `.venv\Scripts\activate`

2. Install the libraries

```
pip install -r requirements.txt
```

3. Put the dataset files into the `data/` folder

- `dataset_event_based.csv`
- `dataset_user_based.csv`

4. Run the program, see "Reproduce the results" below.

The evaluation compares kNN with a popularity baseline on 5 random
train/test splits (500 sampled users each, top 3 jobs, k = 5, 20, 30, 50
and 100). The seeds are fixed, so every run gives the same scores.

## Files

| File | What it does |
|---|---|
| `main.py` | Demo: recommends jobs for one user |
| `src/load_data.py` | Loads the CSV files |
| `src/summarize_data.py` | Summary numbers of the dataset |
| `src/preprocess.py` | Cleans the events, splits them, builds the matrix |
| `src/prepare_data.py` | Runs all preparation steps for one seed |
| `src/knn.py` | Finds neighbours, scores and recommends jobs |
| `src/baseline.py` | Popularity baseline |
| `src/evaluate.py` | Hit rate for kNN and popularity (5 seeds, 5 values of k) |
| `src/stats.py` | Confidence intervals and statistical tests |
| `src/graphics.py` | Creates the chart |

## Reproduce the results

Run these commands from the project folder, in this order:

```
python3 -m src.evaluate
python3 -m src.stats
python3 -m src.graphics
```

| Command | Creates |
|---|---|
| `src.evaluate` | `results/scores_k*.csv`, `results/users_k20_seed*.csv` |
| `src.stats` | `results/summary.csv`, `results/summary_groups.csv` |
| `src.graphics` | `results/hit_rates.pdf` |

## Demo

```
python3 main.py <userId> <number of jobs>
python3 main.py u85 3
```

A user who is not in the data gets the most popular jobs.

## Last commit
perf(knn): use positive exposure weighting and vectorize batch evaluation

- Encode unliked interactions as 0.2 instead of -1 in preprocess.remove_nan()
- Add recommend_batch() using csr_matrix, n_jobs=-1, and vectorized NumPy scoring
- Invert seed and k loops in evaluate.py to avoid redundant data prep and model fitting
- Guard self-removal with errors="ignore" in find_neighbors()