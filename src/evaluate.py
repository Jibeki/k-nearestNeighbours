import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import numpy as np
from src.prepare_data import prepare_data
from src.knn import recommender
from sklearn.neighbors import NearestNeighbors

#jobs a user liked, set {"Nurse", "Baker"}
def liked_jobs_in_test(user: str, test: pd.DataFrame) -> set:
    #compare every userId in test with user, 
    #and store the True/False column as is_user
    is_user: pd.Series = test["userId"] == user
    is_liked: pd.Series = test["liked"] == True
    #combine is_user and is_liked
    combined_table: pd.Series = (is_user) & (is_liked)
    #keep rows
    result: set = set(test[combined_table]["jobName"])
    return result

def evaluate_split(model, test, recoded, matrix_table, top_jobs, k, n_users, seed) -> float:
    users: np.ndarray = test["userId"].unique()
    selected_users: np.ndarray = np.random.default_rng(seed).choice(users, size=n_users,replace=False)
    hits: int = 0
    check: int = 0

    for user in selected_users:
        liked_jobs: set = liked_jobs_in_test(user, test)
        if not liked_jobs:
            continue
        result_from_recommender: list = recommender(model, user, k, recoded, matrix_table, top_jobs)
        check += 1
        if set(result_from_recommender) & liked_jobs:
            hits += 1
    if check == 0:
        return 0.0
    final_result = hits/check
    return final_result

def cross_validate(seeds: list, top_jobs: int, k: int, n_users: int) -> list:
    scores: list = []
    for seed in seeds:
        test, matrix_table, recoded_table = prepare_data(seed)
        model: NearestNeighbors = NearestNeighbors(n_neighbors=k+1, metric = "cosine")
        #model is saving the table inside
        model.fit(recoded_table)
        score: float = evaluate_split(model, test, recoded_table, matrix_table, top_jobs, k, n_users, seed)
        scores.append(score)
        print(f"seed{seed}: {score: .3f}")
    return scores

if __name__ == "__main__":
    scores: list = cross_validate([1, 2, 3, 4, 5], 3, 5, 50)
    print(scores)