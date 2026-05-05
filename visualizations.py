import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

movies = pd.read_csv("tmdb_5000_movies.csv")


def plot_rating_distribution():
    plt.figure(figsize=(12, 5))
    sns.histplot(
        movies['vote_average'], 
        bins=30, 
        color='#6366F1',
        edgecolor='white'
    )
    plt.title("Movie Rating Distribution", fontsize=18, fontweight='bold')
    plt.xlabel("Rating (0-10)", fontsize=13)
    plt.ylabel("Number of Movies", fontsize=13)
    plt.axvline(movies['vote_average'].mean(), color='red', 
                linestyle='--', label=f"Mean: {movies['vote_average'].mean():.1f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("rating_distribution.png", dpi=150)
    plt.show()
    print("Saved: rating_distribution.png")


def plot_top_genres():
    def extract_names(text):
        try:
            return [item['name'] for item in ast.literal_eval(text)]
        except:
            return []

    all_genres = []
    movies['genres'].apply(extract_names).apply(all_genres.extend)

    genre_counts = pd.Series(all_genres).value_counts().head(12)

    plt.figure(figsize=(12, 7))
    bars = plt.barh(
        genre_counts.index[::-1], 
        genre_counts.values[::-1],
        color=plt.cm.viridis(np.linspace(0.2, 0.9, 12))
    )
    plt.title("Top 12 Movie Genres", fontsize=18, fontweight='bold')
    plt.xlabel("Number of Movies", fontsize=13)
    for bar, val in zip(bars, genre_counts.values[::-1]):
        plt.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2, 
                 str(val), va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig("top_genres.png", dpi=150)
    plt.show()
    print("Saved: top_genres.png")


def plot_budget_vs_revenue():
    # Only movies with actual budget and revenue data
    valid = movies[(movies['budget'] > 1000000) & (movies['revenue'] > 1000000)]
    
    plt.figure(figsize=(12, 7))
    scatter = plt.scatter(
        valid['budget'] / 1e6,    # convert to millions
        valid['revenue'] / 1e6,
        c=valid['vote_average'],  # color by rating
        cmap='RdYlGn',
        alpha=0.6,
        s=30
    )
    plt.colorbar(scatter, label='Rating')
    plt.xlabel("Budget (Millions $)", fontsize=13)
    plt.ylabel("Revenue (Millions $)", fontsize=13)
    plt.title("Budget vs Revenue (colored by Rating)", fontsize=18, fontweight='bold')

    # Add diagonal line = break even point
    max_val = max(valid['budget'].max(), valid['revenue'].max()) / 1e6
    plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Break Even')
    plt.legend()
    plt.tight_layout()
    plt.savefig("budget_vs_revenue.png", dpi=150)
    plt.show()
    print("Saved: budget_vs_revenue.png")


def plot_correlation_heatmap():
    cols = ['budget', 'revenue', 'popularity', 'runtime', 
            'vote_average', 'vote_count']
    corr = movies[cols].corr()

    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("Feature Correlation Heatmap", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.show()
    print("Saved: correlation_heatmap.png")


if __name__ == "__main__":
    plot_rating_distribution()
    plot_top_genres()
    plot_budget_vs_revenue()
    plot_correlation_heatmap()