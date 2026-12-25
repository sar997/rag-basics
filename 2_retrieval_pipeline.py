
from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db_huggingface"

# Check whether the vector database exists
if not Path(persistent_directory).is_dir():
    raise FileNotFoundError(
        f"Vector store not found: {persistent_directory}"
    )

print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={
        "device": "cpu",
        "local_files_only": True #To explicitly instruct the embedding model to use only local files
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)

print("Loading ChromaDB vector store...")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    create_collection_if_not_exists=False
)

# Debugging: Check stored documents
stored_documents = db.get(include=[])
total_documents = len(stored_documents["ids"])

print(f"Vector store path: {persistent_directory}")
print(f"Total stored chunks: {total_documents}")

if total_documents == 0:
    print("No documents found. Run ingestion pipeline first.")
    exit(1)

# Search for relevant documents
query = "What is i ate today?"

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

relevant_docs = retriever.invoke(query)

print(f"\nUser Query: {query}")
print(f"Retrieved chunks: {len(relevant_docs)}")

print("\n--- Context ---")

for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:")
    print(f"Source: {doc.metadata.get('source', 'Unknown')}")
    print(f"{doc.page_content}\n")


# Synthetic Questions:
# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"