import pandas as pd
import numpy as np

#investigating the dataset#
def summarize_events(dataset: pd.DataFrame) -> None:
    print("Summarizing Dataset: events")
    print(f"rows and columns: {dataset.shape}")
    print(f"column types: \n{dataset.dtypes}")
    print(f"missing values(sum): {dataset.isna().sum().sum()}\n")
    print(f"missing values(%): {dataset.isna().sum().sum()/dataset.size:.2%}")
    print(f"duplicates: {dataset.duplicated().sum()}")
    print(f"head of the dataset: \n{dataset.head(3)}")
    print(f"valid reactions: {dataset['liked'].unique()}")
    print(f"repeated reactions: {dataset.duplicated(subset=['userId', 'jobName']).sum()}")
    print(f"Counts from events(user): {dataset['userId'].nunique()}")
    print(f"Counts from events(jobs): {dataset['jobName'].nunique()}")
    print(f"Activity per user: \n{dataset.groupby('userId').size().describe()}")

    print(f"the summary is completed.\n")
    
def summarize_users(dataset: pd.DataFrame) -> None:
    print("Summarizing Dataset: users")
    print(f"rows and columns: {dataset.shape}")
    print(f"column types: \n{dataset.dtypes.values_counts()}")
    print(f"missing values(sum): {dataset.isna().sum().sum()}\n")
    print(f"missing values(%): {dataset.isna().sum().sum()/dataset.size:.2%}")
    print(f"duplicates: {dataset.duplicated().sum()}")
    print(f"head of the dataset: \n{dataset.head(3)}")

#clean: only removing duplicates here
def clean_events(dataset: pd.DataFrame) -> pd.DataFrame:
    ''' remove repeated reactions: keep user's latest reaction
        per job'''
    rows_before: int = len(dataset)

    cleaned: pd.DataFrame = dataset.drop_duplicates(
        subset=['userId', 'jobName'], keep='last'
    )

    removed: int = rows_before - len(cleaned)
    #print(f"remove {removed} repeated reactions ({removed/rows_before:.2%})")
    return cleaned