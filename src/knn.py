#you would like this profession.
#it places a user among others with
#similar likes and dislikes,
#then recommends what that group liked.
#new user needs few reactions.

#kNN algorithm

'''Next is knn.py, the heart of the project. The plan for its first function:

->Turn the matrix into numbers kNN can use: NaN → 0.
->Compute the cosine similarity between one user's row and all the others.
->Take the k most similar users.
->Recommend the jobs they liked that this user hasn't seen.'''

#Classifier model?
#number of classes
#is it a classifier?
#prinicipal component analysis

import pandas pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
#pd.Series over Numpy?
#find neighbors
def find_neighbours(user_id: str, matrix_table: pd.DataFrame, k: int) -> pd.Series:


#score the jobs
def score_jobs(neighbours, similars, matrix_table) -> pd.Series:


#return job
def recommender(user: str, k: int) -> str:
