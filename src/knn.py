#number of classes - jobs are classes here
#prinicipal component analysis?

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

#find neighbors
def find_neighbours(user_id: str, matrix_table: pd.DataFrame, k: int) -> pd.Series:
    #what would be object from this function
    model: NearestNeighbors = NearestNeighbors(n_neighbors=k+1, metric = "cosine")
    #model is saving the table inside
    model.fit(matrix_table)
    #i am getting THE user row from matrix table
    user_row: pd.DataFrame = matrix_table.loc[[user_id]]
    #actual results -> ndarray
    distance, positions = model.kneighbors(user_row)
    #print(distance, positions)
    #why inner list?
    distances_flat: np.ndarray = distance[0]
    position_flat: np.ndarray = positions[0]
    #
    neighbours_ids: pd.Index = matrix_table.index[position_flat]
    #
    similarities: np.ndarray  = 1 - distances_flat
    #
    neighbours: pd.Series = pd.Series(similarities, index=neighbours_ids)
    #drop THE user
    neighbours = neighbours.drop(user_id)
    #keep similar taste and drop opposite ones
    neighbours = neighbours[neighbours > 0]
    return neighbours
#returns neighbors' ids(index) and their similarities

#score the jobs - weighting?
def score_jobs(neighbours, similars, matrix_table) -> pd.Series:


#return job
def recommender(user: str, k: int) -> str: