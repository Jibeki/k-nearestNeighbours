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
def kNN(user: str) -> str:
