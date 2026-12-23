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



if __name__ == "__main__":
    print("statistics here:")
    neighbors: list = [20, 100]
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