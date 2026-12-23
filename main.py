import sys
import pandas as pd
from src.summarize_data import summarize_events
from src.summarize_data import summarize_users
from src.summarize_data import clean_events
from src.preprocess import build_matrix
from src.preprocess import split_events, remove_nan
from src.knn import find_neighbors, rank_jobs, recommender
from src.prepare_data import prepare_data
from src.baseline import rank_popular_jobs
from sklearn.neighbors import NearestNeighbors
from src.evaluate import build_test_likes

K_NEIGHBORS: int = 20

def show_comparison(user: str, jobs_to_recommend: list, reactions: dict, interactions: int) -> None:
    print(f"User: {user}, Interactions: {interactions}")
    print("\nkNN recommended:")
    for n, job in enumerate(jobs_to_recommend, start=1):
        print(f"{n}. {job}")

    print("\nActual reaction of the user:")
    hits: int = 0
    for n, job in enumerate(jobs_to_recommend, start=1):
        if job not in reactions:
            status: str = "unseen"
        elif reactions[job] == 1:
            status = "liked"
            hits += 1
        else:
            status = "disliked"
        print(f"{n}. {job}: {status}")

    print(f"\nHits: {hits} of {len(jobs_to_recommend)}")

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
        test, matrix_table, recoded = prepare_data(1)
    except FileNotFoundError:
        print("Problem in preparing data", file=sys.stderr)
        return 1
    #unknown user:
    if user not in recoded.index:
        popular_jobs: list = rank_popular_jobs(matrix_table)[:top_jobs]
        print(f"{user} is a new user. Most popular jobs: \n")
        for n, job in enumerate(popular_jobs, start=1):
            print(f"{n}.{job}")
        return 0

    model = NearestNeighbors(n_neighbors=K_NEIGHBORS+1, metric="cosine")
    model.fit(recoded)
    jobs_to_recommend: list = recommender(model, user, K_NEIGHBORS, recoded, matrix_table, top_jobs)
    
    #actual results from test dataset for comparision
        #this user's real reactions in the test set: job name -> 1 or 0
    user_test: pd.DataFrame = test[test["userId"] == user]
    reactions: dict = dict(zip(user_test["jobName"], user_test["liked"]))
    interactions: int = matrix_table.loc[user].notna().sum()
    show_comparison(user, jobs_to_recommend, reactions, interactions)
    interactions: int = matrix_table.loc[user].notna().sum()

    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))