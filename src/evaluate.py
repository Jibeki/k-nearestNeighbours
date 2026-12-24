import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import numpy as np
from src.prepare_data import prepare_data
from src.knn import recommender
from sklearn.neighbors import NearestNeighbors
from src.baseline import baseline_popularity, rank_popular_jobs

#jobs a user liked, set {"Nurse", "Baker"}
# def liked_jobs_in_test(user: str, test: pd.DataFrame) -> set:
#     #compare every userId in test with user, 
#     #and store the True/False column as is_user
#     is_user: pd.Series = test["userId"] == user
#     is_liked: pd.Series = test["liked"] == True
#     #combine is_user and is_liked
#     combined_table: pd.Series = (is_user) & (is_liked)
#     #keep rows
#     result: set = set(test[combined_table]["jobName"])
#     return result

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
    users: np.ndarray = test["userId"].unique()
    selected_users: np.ndarray = np.random.default_rng(seed).choice(users, size=n_users,replace=False)
    hits: int = 0
    check: int = 0
    rows: list = []
    popular_jobs: list = rank_popular_jobs(matrix_table)

    for user in selected_users:
        liked_jobs: set = test_likes.get(user, set())
        if not liked_jobs:
            continue
        result_from_recommender: list = recommender(model, user, k, recoded, matrix_table, top_jobs, popular_jobs)
        check += 1
        is_hit: int = int(bool(set(result_from_recommender) & liked_jobs))
        interactions: int = matrix_table.loc[user].notna().sum()
        rows.append({"userId": user, "interactions": interactions, "hit": is_hit})
        if set(result_from_recommender) & liked_jobs:
            hits += is_hit
    if k == 20:
        pd.DataFrame(rows).to_csv(f"results/users_k{k}_seed{seed}.csv", index=False)
    if check == 0:
        return 0.0
    final_result = hits/check
    return final_result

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

def save_scores(seeds: list, scores: list, pop_scores: list, path: str) -> None:
    results = pd.DataFrame({"seed": seeds, "kNN": scores, "popularity": pop_scores})
    results.to_csv(path, index=False)
    print(f"results saved to {path}")

if __name__ == "__main__":
    seeds: list = [1, 2, 3, 4, 5]
    k: int = 100
    scores, pop_scores = cross_validate(seeds, 3, k, 500)
    save_scores(seeds, scores, pop_scores, f"results/scores_k{k}.csv")
    print("evaluation finished.")