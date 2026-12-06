"""CODSOFT AI Internship - Task 4: Movie recommendation system.
Content-based filtering (genre profile) + user-based collaborative filtering (cosine similarity)."""
import math
from collections import defaultdict

MOVIES = {
    "Inception": ["sci-fi", "thriller", "action"],
    "Interstellar": ["sci-fi", "drama", "adventure"],
    "The Matrix": ["sci-fi", "action"],
    "The Dark Knight": ["action", "crime", "thriller"],
    "Toy Story": ["animation", "comedy", "family"],
    "Finding Nemo": ["animation", "family", "adventure"],
    "The Godfather": ["crime", "drama"],
    "Pulp Fiction": ["crime", "thriller", "comedy"],
    "Titanic": ["romance", "drama"],
    "The Notebook": ["romance", "drama"],
    "Avengers: Endgame": ["action", "sci-fi", "adventure"],
    "Superbad": ["comedy"],
}

RATINGS = {  # user -> {movie: rating 1-5}
    "Asha":   {"Inception": 5, "Interstellar": 5, "The Matrix": 4, "Toy Story": 2, "Titanic": 2},
    "Ben":    {"Inception": 4, "The Dark Knight": 5, "The Matrix": 5, "Avengers: Endgame": 4},
    "Chitra": {"Toy Story": 5, "Finding Nemo": 5, "Superbad": 3, "Titanic": 3},
    "Dev":    {"The Godfather": 5, "Pulp Fiction": 5, "The Dark Knight": 4, "Inception": 3},
    "Esha":   {"Titanic": 5, "The Notebook": 5, "The Godfather": 3, "Toy Story": 3},
}


def cosine(a: dict, b: dict) -> float:
    common = set(a) & set(b)
    if not common:
        return 0.0
    num = sum(a[k] * b[k] for k in common)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def content_based(user, n=3):
    """Genre-preference profile from the user's ratings (centred on 3), score unseen movies."""
    seen = RATINGS[user]
    profile = defaultdict(float)
    for movie, r in seen.items():
        for g in MOVIES[movie]:
            profile[g] += r - 3
    scores = {}
    for movie, genres in MOVIES.items():
        if movie in seen:
            continue
        scores[movie] = cosine(dict(profile), {g: 1 for g in genres})
    return sorted(scores.items(), key=lambda x: -x[1])[:n]


def collaborative(user, n=3):
    """Similarity-weighted average of ratings from similar users."""
    sims = {u: cosine(RATINGS[user], RATINGS[u]) for u in RATINGS if u != user}
    totals, weights = defaultdict(float), defaultdict(float)
    for other, s in sims.items():
        if s <= 0:
            continue
        for movie, r in RATINGS[other].items():
            if movie not in RATINGS[user]:
                totals[movie] += s * r
                weights[movie] += s
    scores = {m: totals[m] / weights[m] for m in totals}
    return sorted(scores.items(), key=lambda x: -x[1])[:n]


def main():
    print("Users:", ", ".join(RATINGS))
    user = input("Enter a user name: ").strip().title()
    if user not in RATINGS:
        print("Unknown user.")
        return
    print(f"\nContent-based picks for {user}:")
    for m, s in content_based(user):
        print(f"  {m}  (score {s:.2f})")
    print(f"\nCollaborative picks for {user}:")
    for m, s in collaborative(user):
        print(f"  {m}  (predicted rating {s:.2f})")


if __name__ == "__main__":
    main()
