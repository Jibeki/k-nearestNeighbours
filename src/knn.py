#number of classes - jobs are classes here
#prinicipal component analysis?

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.baseline import baseline_popularity
from scipy.sparse import csr_matrix

#find neighbors
def find_neighbors(model, user_id: str, recoded_table: pd.DataFrame) -> pd.Series:
    #i am getting THE user row from matrix table
    user_row: pd.DataFrame = recoded_table.loc[[user_id]]
    #actual results -> ndarray; returns distance = 1 − cosine similarity
    distance, positions = model.kneighbors(user_row)
    #print(distance, positions)
    #kneighbors returns one row per searched user, and [0] takes our only row.
    distances_flat: np.ndarray = distance[0]
    position_flat: np.ndarray = positions[0]
    #turning row numbers into userIds(returned from model.kneighbors)
    neighbours_ids: pd.Index = recoded_table.index[position_flat]
    #converting distance to back to cosine similarity
    similarities: np.ndarray  = 1 - distances_flat
    #saving k+1 neighbors with cosine simmilarities in pd.Series
    neighbours: pd.Series = pd.Series(similarities, index=neighbours_ids)
    #drop THE user
    neighbours = neighbours.drop(user_id, errors="ignore")
    #keep similar taste and drop opposite ones
    neighbours = neighbours[neighbours > 0]
    #returns neighbors' ids(index) and their similarities
    return neighbours

#score the jobs - weighting - closer neighbors count more
#i rank every job?
def rank_jobs(neighbors: pd.Series, recoded: pd.DataFrame) -> pd.Series:
    #get neighbor rows from recorded matrix table; k rows with 1168 jobs columns
    neighbor_rows: pd.DataFrame = recoded.loc[neighbors.index]
    #weighting the similarities
    weighted_rows: pd.DataFrame = neighbor_rows.mul(neighbors, axis=0)
    jobs_ranked: pd.Series = weighted_rows.sum()/neighbors.sum()
    return jobs_ranked

#return jobs in a list
def recommender(model, user: str, k: int, recoded: pd.DataFrame, matrix_table: pd.DataFrame, top_jobs: int, popular_jobs: list, min_similarity=0.0) -> list:
    neighbors_and_similarities_table: pd.Series = find_neighbors(model, user, recoded)
    if neighbors_and_similarities_table.empty or neighbors_and_similarities_table.mean() < min_similarity:
        return baseline_popularity(popular_jobs, matrix_table, top_jobs, user)
    jobs_ranked: pd.Series = rank_jobs(neighbors_and_similarities_table, recoded)
    unseen_jobs: pd.Series = matrix_table.loc[user].isna()
    recommend_jobs: pd.Series = jobs_ranked[unseen_jobs]
    sorted_jobs: pd.Series = recommend_jobs.sort_values(ascending=False)
    top_scorers: pd.Series = sorted_jobs.head(top_jobs)
    top_job_names: list = top_scorers.index.tolist()
    return top_job_names

def recommend_batch(
    model: NearestNeighbors,
    users: list[str],
    k: int,
    recoded: pd.DataFrame,
    matrix_table: pd.DataFrame,
    top_jobs: int,
    popular_jobs: list[str],
    min_similarity: float = 0.0,
) -> dict[str, list[str]]:
    query_sparse = csr_matrix(recoded.loc[users].to_numpy(dtype=np.float32))
    distances, positions = model.kneighbors(query_sparse, n_neighbors=k + 1)
    similarities: np.ndarray = 1.0 - distances

    R: np.ndarray = recoded.to_numpy(dtype=np.float32)
    unseen_mask: np.ndarray = matrix_table.loc[users].isna().to_numpy()
    job_names: np.ndarray = recoded.columns.to_numpy()
    user_to_pos: dict[str, int] = {u: idx for idx, u in enumerate(recoded.index)}

    results: dict[str, list[str]] = {}
    for i, user in enumerate(users):
        mask = (positions[i] != user_to_pos[user]) & (similarities[i] > 0)
        sims = similarities[i][mask]
        if sims.size == 0 or sims.mean() < min_similarity:
            results[user] = baseline_popularity(
                popular_jobs, matrix_table, top_jobs, user
            )
            continue

        scores = sims @ R[positions[i][mask]]
        scores = np.where(unseen_mask[i], scores, -np.inf)
        top_idx = np.argsort(-scores, kind="stable")[:top_jobs]
        results[user] = job_names[top_idx].tolist()

    return results
