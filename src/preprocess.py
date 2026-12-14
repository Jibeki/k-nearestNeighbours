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