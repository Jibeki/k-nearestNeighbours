import sys
import pandas as pd
from src.summarize_data import summarize_events
from src.summarize_data import summarize_users
from src.summarize_data import clean_events
from src.preprocess import build_matrix
from src.preprocess import split_events, remove_nan
from src.knn import find_neighbours, rank_jobs, recommender
from src.prepare_data import prepare_data
from sklearn.neighbors import NearestNeighbors

K_NEIGHBORS: int = 5

def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Number of arguments are not correct", file=sys.stderr)
        return 1
    top_jobs: int
    user: str = argv[1]

    try:
        top_jobs = int(argv[2])
    except ValueError:
        print("The second argument is not a number", file=sys.stderr)
        return 1
    if top_jobs <= 0:
        print("the number should be greater than 0", file=sys.stderr)
        return 1
    
    #load → clean → split → build matrix → recode.
    matrix_table: pd.DataFrame
    recoded: pd.DataFrame
    try:
        matrix_table, recoded = prepare_data()
    except FileNotFoundError:
        print("Problem in preparing data", file=sys.stderr)
        return 1
    if user not in recoded.index:
        print(f"User {user} not found", file=sys.stderr)
        return 1
    model = NearestNeighbors(n_neighbors=k+1, metric=cosine)
    model.fit(recoded)
    jobs_to_recommend: list = recommender(model, user, K_NEIGHBORS, recoded, matrix_table, top_jobs)
    print(f"Jobs recommended for {user}:\n")
    for n, job in enumerate(jobs_to_recommend, start=1):
        print(f"{n}.{job}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))