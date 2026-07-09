"""
Interactive CLI for the Bollywood Song Recommendation System.
Run: python3 main.py
"""

from recommender import BollywoodRecommender

DATA_PATH = "data/bollywood_songs.csv"


def print_menu():
    print("\n" + "=" * 50)
    print(" BOLLYWOOD SONG RECOMMENDER")
    print("=" * 50)
    print("1. Get recommendations from a song")
    print("2. Browse songs by genre / mood / era")
    print("3. List all songs in dataset")
    print("4. Exit")


def main():
    rec = BollywoodRecommender(DATA_PATH)

    while True:
        print_menu()
        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            song = input("Enter a song name (e.g. 'Tum Hi Ho', 'Chaiyya Chaiyya'): ").strip()
            top_n = input("How many recommendations? [default 5]: ").strip()
            top_n = int(top_n) if top_n.isdigit() else 5

            recs, matched = rec.recommend(song, top_n=top_n)
            if recs is None:
                print(f"\n{matched}")
            else:
                print(f"\nBecause you liked: {matched}\n")
                print(recs.to_string(index=False))

        elif choice == "2":
            genre = input("Genre (e.g. Romantic, Dance, Patriotic) [Enter to skip]: ").strip() or None
            mood = input("Mood (e.g. Sad, Energetic, Uplifting, Calm) [Enter to skip]: ").strip() or None
            era = input("Era (e.g. 1970s, 2000s, 2010s) [Enter to skip]: ").strip() or None
            results = rec.recommend_by_filters(genre=genre, mood=mood, era=era, top_n=10)
            if results.empty:
                print("\nNo songs matched those filters.")
            else:
                print(f"\n{results.to_string(index=False)}")

        elif choice == "3":
            print(f"\n{rec.list_songs().to_string(index=False)}")

        elif choice == "4":
            print("Dhanyavaad! Bye 👋")
            break

        else:
            print("Invalid choice, try again.")


if __name__ == "__main__":
    main()