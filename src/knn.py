#number of classes - jobs are classes here
#prinicipal component analysis?

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

#find neighbors
def find_neighbors(user_id: str, recoded_table: pd.DataFrame, k: int) -> pd.Series:
    #creates an empty model for fitting
    model: NearestNeighbors = NearestNeighbors(n_neighbors=k+1, metric = "cosine")
    #model is saving the table inside
    model.fit(recoded_table)
    #i am getting THE user row from matrix table
    user_row: pd.DataFrame = recoded_table.loc[[user_id]]
    #actual results -> ndarray; returns distance = 1 − cosine similarity
    distance, positions = model.kneighbors(user_row)
    #print(distance, positions)
    #kneighbors returns one row per searched user, and [0] takes our only row.
    distances_flat: np.ndarray = distance[0]
    position_flat: np.ndarray = positions[0]
    #turning row numbers into userIds(returned from model.kneighbors)
    neighbours_ids: pd.Index = matrix_table.index[position_flat]
    #converting distance to back to cosine similarity
    similarities: np.ndarray  = 1 - distances_flat
    #saving k+1 neighbors with cosine simmilarities in pd.Series
    neighbours: pd.Series = pd.Series(similarities, index=neighbours_ids)
    #drop THE user
    neighbours = neighbours.drop(user_id)
    #keep similar taste and drop opposite ones
    neighbours = neighbours[neighbours > 0]
    #returns neighbors' ids(index) and their similarities
    return neighbours

#score the jobs - weighting?
#i rank every job?
def rank_jobs(neighbors: pd.Series, recoded: pd.DataFrame) -> pd.Series:
    #get neighbor rows from recorded matrix table; k rows with 1168 jobs columns
    neighbor_rows: pd.DataFrame = recoded.loc[neighbors.index]
    #weighting the similarities
    weighted_rows: pd.DataFrame = neighbor_rows.mul(neighbors, axis=0)
    jobs_ranked: pd.Series = weighted_rows.sum()/neighbors.sum()
    return jobs_ranked

#return jobs in a list
def recommender(user: str, k: int, recoded: pd.DataFrame, matrix_table: pd.DataFrame, top_jobs: int) -> list:
    neighbors_and_similarities_table: pd.Series = find_neighbors(user, recoded, k)
    jobs_ranked: pd.Series = rank_jobs(neighbors_and_similarities_table, recoded)
    unseen_jobs: pd.Series = matrix_table.loc[user].isna()
    recommend_jobs: pd.Series = jobs_ranked[unseen_jobs]
    sorted_jobs: pd.Series = recommend_jobs.sort_values(ascending=False)
    top_scorers: pd.Series = sorted_jobs.head(top_jobs)
    top_job_names: list = top_scorers.index.tolist()
    return top_job_names