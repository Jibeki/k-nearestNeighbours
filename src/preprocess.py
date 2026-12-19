import pandas as pd

#creating a matrix table
#kNN = distances between vectors
'''users must be vectors, and all users together form the matrix. The pivot is just the reshaping step that gets you there.'''
'''turn the long events tbale into a user X job matrix(1/0/NaN)'''

def build_matrix(events_clean: pd.DataFrame) -> pd.DataFrame:
    events_matrix: pd.DataFrame = events_clean.pivot_table(index='userId',
                            columns='jobName', values='liked')
    
    print(f"matrix shape:\n{events_matrix.shape}")
    print(f"NaN share: {events_matrix.isna().sum().sum()/events_matrix.size:.2%}")

    return events_matrix

def remove_nan(train: pd.DataFrame) -> pd.DataFrame:
    #functions return new objects
    #can't copy objects by assignment
    matrix_table: pd.DataFrame = train.replace(0, -1)
    matrix_table = matrix_table.fillna(0)
    print(f"the result from remove nan function: {matrix_table.isna().sum().sum()}")
    return matrix_table

#cross-validation: training and test sets
#train set: the reactons kNN is allowed to see.
#it build the matrix and finds neighbors from these
#test set: the hidden reactions, comparing with actual user vs kNN
def split_events(events_clean: pd.DataFrame, test_share: float=0.2, seed=42) -> tuple:
    #i need to split the user(not wholly) info in two: train and test
    test: pd.DataFrame = events_clean.groupby('userId').sample(frac=test_share,
                                                        random_state=seed)
    #drop test values
    train: pd.DataFrame = events_clean.drop(test.index)
    
    #why return tuple?
    return train, test
