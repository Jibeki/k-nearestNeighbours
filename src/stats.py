import pandas as pd
import numpy as np
#import matplotlib.pyplot as plot
from scipy import stats
from scipy.stats import sem

#descriptive:
#standard error and 95% confidence intervals
#paired(depedent-samples)
#independent-samples T-TEST
#correlation??
#test assumptions
#Normalisation for kNN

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
    print("statistics here:")
    neighbors: list = [5, 20, 30, 50, 100]
    
    for k in neighbors:
        results: pd.DataFrame = pd.read_csv(f"results/scores_k{k}.csv")
        print(f"k = {k}")
        for method in ["kNN", "popularity"]:
            mean, sd = describe_scores(results[method])
            print(f"{method}: mean {mean:.3f}, sd {sd:.3f}")
            low, high = confidence_interval(results[method])
            print(f"95% Confidence interval: {low:.3f} to {high:.3f}")
        t_stat, p_value, shapiro_p = compare_methods(results)
        print(f"paired t-test: t {t_stat:.2f}, p {p_value:.5f}")
        print(f"Shapiro-Wilk: p {shapiro_p:.3f}")

    #few vs many interactions, only for k = 20 and seed 1
    print("few vs many interactions (k = 20, seed 1)")
    users: pd.DataFrame = pd.read_csv("results/users_k20_seed1.csv")
    few_mean, many_mean, levene_p, t_stat, p_value = compare_groups(users)
    print(f"few: hit rate {few_mean:.3f}, many: hit rate {many_mean:.3f}")
    print(f"Levene: p {levene_p:.3f}")
    print(f"independent t-test: t {t_stat:.2f}, p {p_value:.5f}")
    correlation, p_value = correlate_interactions(users)
    print(f"Spearman correlation: {correlation:.3f}, p {p_value:.5f}")