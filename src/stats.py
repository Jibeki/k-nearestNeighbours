import pandas as pd
import numpy as np
import matplotlib.pyplot as plot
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
    mean: float = describe_scores(scores)
    n: int = len(scores)
    #uncertainty of the mean
    standard_error: float = sem(scores)
    #97.5% point, because 2.5% is cut off or each side
    t_value: float = stats.t.ppf(0.975, df=n-1)
    #margin of error
    margin: float = t_value * standard_error
    return mean-margin, mean+margin

#t-test and p value
def compare_method() -> float:


if __name__ == "__main__":
    print("statistics here:")
    neighbors: list = [5, 20, 50, 80, 100]
    for k in neighbors:
        results: pd.DataFrame = pd.read_csv(f"results/scores_k{k}.csv")
        print(f"k = {k}")
        for method in ["kNN", "popularity"]:
            mean, sd = describe_scores(results[method])
            print(f"{method}: mean {mean:.3f}, sd {sd:.3f}")
            low, high = confidence_interval(results[method])
            print(f"95% Confidence interval: {low:.3f} to {high:.3f}")