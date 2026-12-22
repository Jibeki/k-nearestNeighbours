import pandas as pd

def rank_popular_jobs(matrix_table) -> list:
    is_liked: pd.DataFrame = matrix_table == 1
    like_counts: pd.Series = is_liked.sum()
    jobs_ranked: pd.Series = like_counts.sort_values(ascending=False)
    jobs_list: list = jobs_ranked.index.tolist()
    return jobs_list

def baseline_popularity(popular_jobs: list, matrix_table: pd.DataFrame, top_jobs: int, user: str) -> list:
    # True for every job this user has not seen
    unseen_jobs_user: pd.Series = matrix_table.loc[user].isna()
    result: list = []
    # go through the jobs from most to least popular
    for job in popular_jobs:
        if unseen_jobs_user[job]:
            result.append(job)
        # stop as soon as we have enough jobs
        if len(result) == top_jobs:
            break
    return result