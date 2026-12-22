#kNN Job recommendation project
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

4. Run the evaluation

```
python3 -m src.evaluate
```

This compares kNN with a popularity baseline on 5 random train/test
splits (500 sampled users each, top 3 jobs). The scores are printed and saved to
`results/scores_k<k>.csv`. To test another number of neighbours,
change `k` at the bottom of `src/evaluate.py`.