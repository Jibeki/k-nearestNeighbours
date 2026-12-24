import pandas as pd
import matplotlib.pyplot as plt
from src.stats import describe_scores, confidence_interval

def plot_hit_rates() -> None:
    k20: pd.DataFrame = pd.read_csv("results/scores_k20.csv")
    k100: pd.DataFrame = pd.read_csv("results/scores_k100.csv")
    
    labels: list = ["kNN (k=20)", "k=100", "Popularity"]
    all_scores: list = [k20["kNN"], k100["kNN"], k20["popularity"]]
    means: list = []
    errors: list = []

    for scores in all_scores:
        mean, sd = describe_scores(scores)
        low, high = confidence_interval(scores)
        means.append(mean)
        errors.append(high - mean)

    plt.figure(figsize=(5, 3.5))
    plt.bar(labels, means, yerr=errors, capsize=6, color=["#0271BB", "#B6BFC3", "#3B515B"])
    plt.ylabel("Hit rate at 3")
    plt.ylim(0, 0.6)
    plt.tight_layout()
    plt.savefig("results/hit_rates.pdf")

if __name__ == "__main__":
    plot_hit_rates()