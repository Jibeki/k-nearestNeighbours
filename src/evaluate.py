import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import numpy as np
from src.prepare_data import prepare_data
from src.knn import recommender
from sklearn.neighbors import NearestNeighbors
from src.baseline import baseline_popularity, rank_popular_jobs
from src.knn import find_neighbors
from src.baseline import rank_popular_jobs, baseline_popularity

def build_test_likes(test: pd.DataFrame) -> dict:
    is_liked: pd.Series = test["liked"] == True
    liked_rows: pd.DataFrame = test[is_liked]
    #every user gets their own row with liked jobs
    job_per_user = liked_rows.groupby("userId")["jobName"]
    #turning rows into a set for uniqueness
    job_sets: pd.Series = job_per_user.apply(set)
    #turn it to dictionary
    likes_by_user: dict = job_sets.to_dict()
    return likes_by_user

def evaluate_popularity(test_likes, matrix_table, test, top_jobs, n_users, seed) -> float:
    users: np.ndarray = test["userId"].unique()
    selected_users: np.ndarray = np.random.default_rng(seed).choice(users, size=n_users,replace=False)
    hits: int = 0
    check: int = 0
    popular_jobs: list = rank_popular_jobs(matrix_table)

    for user in selected_users:
        liked_jobs: set = test_likes.get(user, set())
        if not liked_jobs:
            continue
        result_from_popularity_baseline: list = baseline_popularity(popular_jobs,matrix_table, top_jobs, user)
        check += 1
        if set(result_from_popularity_baseline) & liked_jobs:
            hits += 1
    if check == 0:
        return 0.0
    final_result = hits/check
    return final_result

def evaluate_split(test_likes, model, test, recoded, matrix_table, top_jobs, k, n_users, seed) -> float:
    #pick random test users, the same ones for the same seed
    users: np.ndarray = test["userId"].unique()
    selected_users: np.ndarray = np.random.default_rng(seed).choice(users, size=n_users, replace=False)
    popular_jobs: list = rank_popular_jobs(matrix_table)
    hits: int = 0
    check: int = 0
    rows: list = []

    for user in selected_users:
        liked_jobs: set = test_likes.get(user, set())
        #without likes in the test set, a hit is impossible
        if not liked_jobs:
            continue
        recommended: list = recommender(model, user, k, recoded, matrix_table, top_jobs, popular_jobs)
        #hit = at least one recommended job was liked
        is_hit: int = int(bool(set(recommended) & liked_jobs))
        hits += is_hit
        check += 1
        interactions: int = matrix_table.loc[user].notna().sum()
        rows.append({"userId": user, "interactions": interactions, "hit": is_hit})

    #stats.py needs these files for few vs many
    if k == 20:
        pd.DataFrame(rows).to_csv(f"results/users_k{k}_seed{seed}.csv", index=False)
    if check == 0:
        return 0.0
    return hits / check

def cross_validate(seeds: list, top_jobs: int, k: int, n_users: int) -> tuple:
    scores: list = []
    pop_scores: list = []
    for seed in seeds:
        test, matrix_table, recoded_table = prepare_data(seed)
        test_likes: dict = build_test_likes(test)
        model: NearestNeighbors = NearestNeighbors(n_neighbors=k+1, metric = "cosine")
        #model is saving the table inside
        model.fit(recoded_table)
        score: float = evaluate_split(test_likes, model, test, recoded_table, matrix_table, top_jobs, k, n_users, seed)
        pop_score: float = evaluate_popularity(test_likes, matrix_table, test, top_jobs, n_users, seed)
        scores.append(score)
        pop_scores.append(pop_score)
        print(f"seed {seed}: knn {score:.3f}, popularity {pop_score:.3f}")
    return scores, pop_scores

#def save_scores(seeds: list, scores: list, pop_scores: list, path: str) -> None:
    #results = pd.DataFrame({"seed": seeds, "kNN": scores, "popularity": pop_scores})
    #results.to_csv(path, index=False)
    #print(f"results saved to {path}")

if __name__ == "__main__":
    seeds: list = [1, 2, 3, 4, 5]
    for k in [5, 20, 30, 50, 100]:
        scores, pop_scores = cross_validate(seeds, 3, k, 500)
        table: pd.DataFrame = pd.DataFrame({"seed": seeds, "kNN": scores, "popularity": pop_scores})
        table.to_csv(f"results/scores_k{k}.csv", index=False)
    print("evaluation finished.")