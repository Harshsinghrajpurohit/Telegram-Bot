from app.main import build_vector_store, get_settings


def main() -> None:
    settings = get_settings()
    vector_store = build_vector_store(settings)
    print(f"Built vector store with {vector_store.index.ntotal} chunks")


if __name__ == "__main__":
    main()
