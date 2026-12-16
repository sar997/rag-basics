from pathlib import Path

from langchain_community.document_loaders import TextLoader, DirectoryLoader


def main():
    docs_dir = Path(__file__).resolve().parent / "docs"
    if not docs_dir.is_dir():
        raise SystemExit(f"Create {docs_dir} and add a UTF-8 .txt file.")

    print(f"Loading documents from {docs_dir}")
    loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    if not documents:
        raise SystemExit(f"No .txt files found in {docs_dir}.")

    print(f"Loaded {len(documents)} document(s).")


if __name__ == "__main__":
    main()
