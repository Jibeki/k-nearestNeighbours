import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from src.stats import describe_scores, confidence_interval

def plot_hit_rates() -> None:
    k_neighbors: list = [5, 20, 30, 50, 100]
    means: list = []
    errors: list = []
    
    for k in k_neighbors:
        table: pd.DataFrame = pd.read_csv(f"results/scores_k{k}.csv")
        mean, sd = describe_scores(table["kNN"])
        low, high = confidence_interval(table["kNN"])
        means.append(mean)
        errors.append(high - mean)

    popularity_mean: float = table["popularity"].mean()

    plt.figure(figsize=(5, 3.5))
    plt.errorbar(k_neighbors, means, yerr=errors, marker="o", capsize=5, color="#0271BB", label="kNN")
    plt.axhline(popularity_mean, linestyle="--", color="#3B515B", label="Popularity")
    plt.xlabel("Number of neighbours k")
    plt.ylabel("Hit rate at 3")
    plt.xticks(k_neighbors)
    plt.ylim(0, 1)
    #a mark every 10%; the stop value is not included, so 1.1 is needed to get 1.0
    plt.yticks(np.arange(0, 1.1, 0.1))
    #show 0.6 as 60%; xmax is the value that means 100%
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    plt.grid(axis="y", alpha=0.3)
    #write the exact value above each dot and its error bar
    for k, mean, error in zip(k_neighbors, means, errors):
        plt.text(k, mean + error + 0.02, f"{mean:.1%}", ha="center", fontsize=7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/hit_rates.pdf")

if __name__ == "__main__":
    plot_hit_rates()