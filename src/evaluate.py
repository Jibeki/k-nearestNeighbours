import time
from scipy.sparse import csr_matrix
from src.knn import recommend_batch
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

    eval_users: list[str] = [u for u in selected_users if test_likes.get(u)]
    if not eval_users:
        return 0.0

    recs_by_user = recommend_batch(
        model, eval_users, k, recoded, matrix_table, top_jobs, popular_jobs
    )
    interactions_series = matrix_table.loc[eval_users].notna().sum(axis=1)

    hits: int = 0
    rows: list[dict[str, object]] = []
    for user in eval_users:
        is_hit: int = int(bool(set(recs_by_user[user]) & test_likes[user]))
        hits += is_hit
        rows.append(
            {"userId": user, "interactions": int(interactions_series[user]), "hit": is_hit}
        )

    #stats.py needs these files for few vs many
    if k == 20:
        pd.DataFrame(rows).to_csv(f"results/users_k{k}_seed{seed}.csv", index=False)
    return hits / len(eval_users)

def run_benchmark(seeds: list[int], k_values: list[int], top_jobs: int, n_users: int) -> None:
    records: dict[int, list[dict[str, float | int]]] = {k: [] for k in k_values}

    for seed in seeds:
        test, matrix_table, recoded_table = prepare_data(seed)
        test_likes: dict[str, set[str]] = build_test_likes(test)

        model = NearestNeighbors(metric="cosine", n_jobs=-1)
        model.fit(csr_matrix(recoded_table.to_numpy(dtype=np.float32)))

        pop_score: float = evaluate_popularity(test_likes, matrix_table, test, top_jobs, n_users, seed)

        for k in k_values:
            score: float = evaluate_split(test_likes, model, test, recoded_table, matrix_table, top_jobs, k, n_users, seed)
            records[k].append({"seed": seed, "kNN": score, "popularity": pop_score})
            print(f"seed {seed} | k={k}: knn {score:.3f}, popularity {pop_score:.3f}")

    for k, rows in records.items():
        pd.DataFrame(rows).to_csv(f"results/scores_k{k}.csv", index=False)


if __name__ == "__main__":
    start: float = time.perf_counter()
    run_benchmark(seeds=[1, 2, 3, 4, 5], k_values=[5, 20, 30, 50, 100], top_jobs=3, n_users=500)
    print(f"evaluation finished in {time.perf_counter() - start:.2f}s.")
