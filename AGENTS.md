# Repository Guidelines

## Project Structure

This Python 3.11 project builds a local ChromaDB index from text documents. The numbered scripts live in the repository root. `0_verify_docs.py` checks document loading. `1_ingestion_pipeline.py` loads text, splits it into chunks, requests OpenAI embeddings, and persists the index in `db/chroma_db/`.

Place UTF-8 `.txt` files directly in `docs/`. Verification searches subdirectories recursively, but ingestion only reads `docs/*.txt`. A file can pass verification and still be missing from the index.

## Development Commands

Run these commands from the repository root with Docker Desktop running.

- `docker compose build` builds the Python image. Rebuild after changing pinned dependencies in `requirements.txt`.
- `docker compose run --rm python` opens a Python shell. Compose mounts the project at `/workspace`, so script edits take effect immediately.
- `docker compose run --rm python python 0_verify_docs.py` reports the document count.
- `docker compose run --rm python python 1_ingestion_pipeline.py` runs ingestion. The embedded database works without the optional HTTP server.

## Coding Style

Use four spaces for indentation and `snake_case` for functions and variables. Follow the numbered script pattern, such as `2_query_index.py`. Keep each processing step in a separate function and call `main()` under the `if __name__ == "__main__":` guard. No formatter or linter is configured.

## Testing

There is no automated test suite or coverage threshold. Run verification and compare the count with the expected text files. For ingestion changes, use a small sample, inspect the reported chunk count, and confirm the index is saved. Check missing and empty input directories when changing loaders.

## Configuration and Contributions

Set `OPENAI_API_KEY` in the local `.env` file. Ingestion sends document text to OpenAI and may incur charges. Use approved sample data. Keep `.env`, `venv/`, and generated `db/` files out of commits.

Git history is unavailable in this checkout. Use short imperative commit subjects such as `Align document loader patterns`. In pull requests, describe the change, link related issues, and include verification commands and results.