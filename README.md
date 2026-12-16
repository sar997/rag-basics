# RAG Basics

This local study environment uses Python 3.11 and embedded ChromaDB. The ChromaDB version matches the [course requirements](https://github.com/harishneel1/rag-for-beginners/blob/main/requirements.txt).

With Docker Desktop running, build the image and check the installed version from PowerShell in this directory.

```powershell
docker compose build
docker compose run --rm python python -c "import chromadb; print(chromadb.__version__)"
```

Open a Python prompt or run a script you write in this directory.

```powershell
docker compose run --rm python
docker compose run --rm python python chapter01.py
```

The project directory is mounted at `/workspace`, so script edits are available immediately. To store Chroma data between runs, use `chromadb.PersistentClient(path="chroma_data")` in your script.

As you reach a chapter that needs another package, add it to `requirements.txt` and run `docker compose build` again.

## Local ChromaDB URL

Start the optional ChromaDB HTTP server when you want to connect to it over HTTP.

```powershell
docker compose up -d --build chroma
Invoke-RestMethod http://127.0.0.1:8765/api/v2/heartbeat
```

The base URL is `http://127.0.0.1:8765`. This serves the ChromaDB API. From another container in this Compose project, the address is `http://chroma:8000`. From a Python shell on Windows with ChromaDB installed, connect with `chromadb.HttpClient(host="127.0.0.1", port=8765)`.

The RAG Basics Compose project has its own network and server data volume. Port 8765 is bound to Windows loopback and is separate from the PashuRakshak development ports 8000 and 8080. The server stores its data in the Compose volume. Embedded ChromaDB stores its data wherever you point `PersistentClient`.

Run `docker compose --profile server down` to stop and remove the RAG Basics containers and network while retaining server data. For `sb.ragbasics.com` to resolve locally, Windows would need a hosts entry pointing that name to `127.0.0.1`. You would still use port 8765 unless you configure a reverse proxy.
