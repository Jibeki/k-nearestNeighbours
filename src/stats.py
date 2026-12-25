import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import sem

def describe_scores(scores: pd.Series) -> tuple:
    #average hit rate over 5 seeds
    mean: float = scores.mean()
    #how much the hit rate varies between seeds
    sd: float = scores.std()
    return mean, sd

def confidence_interval(scores: pd.Series) -> tuple:
    mean: float = scores.mean()
    n: int = len(scores)
    #uncertainty of the mean
    standard_error: float = stats.sem(scores)
    #97.5% point, because 2.5% is cut off or each side
    t_value: float = stats.t.ppf(0.975, df=n-1)
    #margin of error
    margin: float = t_value * standard_error
    return mean-margin, mean+margin

#t-test and p value
def compare_methods(results: pd.DataFrame) -> tuple:
    knn_scores: pd.Series = results["kNN"]
    popularity_scores: pd.Series = results["popularity"]
    t_stat, p_value = stats.ttest_rel(knn_scores, popularity_scores)
    differences: pd.Series = knn_scores - popularity_scores
    shapiro_stat, shapiro_p = stats.shapiro(differences)
    return t_stat, p_value, shapiro_p

#independent t-test: users with few vs many interactions
def compare_groups(users: pd.DataFrame) -> tuple:
    #the median splits the users into two halves
    limit: float = users["interactions"].median()
    few: pd.Series = users[users["interactions"] <= limit]["hit"]
    many: pd.Series = users[users["interactions"] > limit]["hit"]
    #do both groups vary equally?
    levene_stat, levene_p = stats.levene(few, many)
    #independent, because the groups are different users
    t_stat, p_value = stats.ttest_ind(few, many, equal_var=levene_p > 0.05)
    return few.mean(), many.mean(), levene_p, t_stat, p_value

#do users with more interactions get more hits?
def correlate_interactions(users: pd.DataFrame) -> tuple:
    correlation, p_value = stats.spearmanr(users["interactions"], users["hit"])
    return correlation, p_value

if __name__ == "__main__":
    rows: list = []

    for k in [5, 20, 30, 50, 100]:
        results: pd.DataFrame = pd.read_csv(f"results/scores_k{k}.csv")
        knn_mean, knn_sd = describe_scores(results["kNN"])
        knn_low, knn_high = confidence_interval(results["kNN"])
        pop_mean, pop_sd = describe_scores(results["popularity"])
        pop_low, pop_high = confidence_interval(results["popularity"])
        t_stat, p_value, shapiro_p = compare_methods(results)
        rows.append({"k": k,
                     "knn_mean": knn_mean, "knn_sd": knn_sd, "knn_low": knn_low, "knn_high": knn_high,
                     "pop_mean": pop_mean, "pop_sd": pop_sd, "pop_low": pop_low, "pop_high": pop_high,
                     "t": t_stat, "p": p_value, "shapiro_p": shapiro_p})
    pd.DataFrame(rows).to_csv("results/summary.csv", index=False)

    #few vs many interactions (k = 20): one row per seed
    group_rows: list = []
    for seed in [1, 2, 3, 4, 5]:
        users: pd.DataFrame = pd.read_csv(f"results/users_k20_seed{seed}.csv")
        few_mean, many_mean, levene_p, t_stat, p_value = compare_groups(users)
        correlation, correlation_p = correlate_interactions(users)
        group_rows.append({"seed": seed, "few": few_mean, "many": many_mean, "levene_p": levene_p,
                           "t": t_stat, "p": p_value,
                           "spearman": correlation, "spearman_p": correlation_p})
    pd.DataFrame(group_rows).to_csv("results/summary_groups.csv", index=False)