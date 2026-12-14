import pandas as pd
import numpy as np

#datasets are loaded to what?
events = pd.read_csv("data/dataset_event_based.csv")
users = pd.read_csv("data/dataset_user_based.csv")

#investigating the dataset#
def summarize_events(dataset: pd.DataFrame) -> None:
    print(f"Summarizing Dataset: events")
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
    print(f"Summarizing Dataset: users")
    print(f"rows and columns: {dataset.shape}")
    print(f"column types: \n{dataset.dtypes}")
    print(f"missing values(sum): {dataset.isna().sum().sum()}\n")
    print(f"missing values(%): {dataset.isna().sum().sum()/dataset.size:.2%}")
    print(f"duplicates: {dataset.duplicated().sum()}")
    print(f"head of the dataset: \n{dataset.head(3)}")

#clean: 
def clean_events(dataset: pd.DataFrame) -> pd.DataFrame:
    ''' remove repeated reactions: keep user's latest reaction
        per job'''
    rows_before: int = len(dataset)

    cleaned: pd.DataFrame = dataset.drop_duplicates(
        subset=['userId', 'jobName'], keep='last'
    )

    removed: int = rows_before - len(cleaned)
    print(f"remove {removed} repeated reactions ({removed/rows_before:.2%})")
    return cleaned

summarize_events(events)
summarize_users(users)

events_clean: pd.DataFrame = clean_events(events)
print(f"users: {events_clean['userId'].nunique()} vs {users.shape[0]}")
print(f"jobs:  {events_clean['jobName'].nunique()} vs {users.shape[1] - 1}")