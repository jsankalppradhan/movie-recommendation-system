from recommender import (load_data, build_content_model, build_collab_model,
                         content_recommend, collab_recommend, hybrid_recommend)


def display(matched: str, results, label: str):
    if not matched:
        print(f"\n  ⚠  {results}")
        return
    print(f"\n  ┌─ [{label}] Because you liked '{matched}':")
    if isinstance(results, str):
        print(f"  │  ⚠  {results}")
    elif not results:
        print("  │  ⚠  Not enough data.")
    else:
        for i, (title, score) in enumerate(results, 1):
            bar = "█" * int(score * 20)
            print(f"  │  {i}. {title:<45} {score:.3f} {bar}")
    print("  └" + "─" * 55)


def main():
    print("\n  Loading data and building models...")
    movies, ratings = load_data()
    content_sim = build_content_model(movies)
    collab_sim, collab_ids = build_collab_model(ratings)

    print("\n" + "═" * 60)
    print("         🎥  Movie Recommendation System")
    print("═" * 60)
    print(f"  {len(movies)} movies  │  {ratings['user_id'].nunique()} users  │  {len(ratings)} ratings")
    print("\n  Movies List:")
    for _, row in movies.iterrows():
        print(f"    [{row['movie_id']:>3}] {row['title']}")

    while True:
        print("\n" + "─" * 60)
        title = input("  🎬 Enter any movie title (or 'quit'): ").strip()
        if title.lower() == "quit":
            break
        if not title:
            continue

        print("  Method? [1] Hybrid (Best)  [2] Content-Based  [3] Collaborative")
        method = input("  Choice: ").strip()

        if method == "1" or method == "":
            matched, results = hybrid_recommend(title, movies, content_sim, collab_sim, collab_ids)
            display(matched, results, "Hybrid")

        elif method == "2":
            matched, results = content_recommend(title, movies, content_sim)
            display(matched, results, "Content-Based")

        elif method == "3":
            matched, results = collab_recommend(title, movies, collab_sim, collab_ids)
            if results is None and matched:
                print(f"  ℹ  No collaborative data for '{matched}', using content-based.")
                _, results = content_recommend(matched, movies, content_sim)
                display(matched, results, "Content-Based (fallback)")
            else:
                display(matched, results, "Collaborative")
        else:
            print("  ⚠  Please enter 1, 2, or 3.")

    print("\n  Goodbye! 🍿\n")


if __name__ == "__main__":
    main()
