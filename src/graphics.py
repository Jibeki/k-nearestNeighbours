import pandas as pd
import matplotlib.pyplot as plt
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
    plt.ylim(0, 0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/hit_rates.pdf")

if __name__ == "__main__":
    plot_hit_rates()