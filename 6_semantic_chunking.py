
import os

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)


# --------------------------------------------------
# 2. Sample document
# --------------------------------------------------

tesla_text = """Tesla's Q3 Results
Tesla reported record revenue of $25.2B in Q3 2024.
The company exceeded analyst expectations by 15%.
Revenue growth was driven by strong vehicle deliveries.

Model Y Performance
The Model Y became the best-selling vehicle globally, with 350,000 units sold.
Customer satisfaction ratings reached an all-time high of 96%.
Model Y now represents 60% of Tesla's total vehicle sales.

Production Challenges
Supply chain issues caused a 12% increase in production costs.
Tesla is working to diversify its supplier base.
New manufacturing techniques are being implemented to reduce costs."""


# --------------------------------------------------
# 3. Initialize Hugging Face embeddings
# --------------------------------------------------

print("Loading embedding model...")
print(f"Embedding model: {EMBEDDING_MODEL}")

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={
        "device": EMBEDDING_DEVICE,
        "local_files_only": True
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# --------------------------------------------------
# 4. Initialize Semantic Chunker
# --------------------------------------------------

semantic_splitter = SemanticChunker(
    embeddings=embedding_model,
    buffer_size=1,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=70
)


# --------------------------------------------------
# 5. Generate semantic chunks
# --------------------------------------------------

print("\nGenerating semantic chunks...")

chunks = semantic_splitter.split_text(tesla_text)


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("SEMANTIC CHUNKING RESULTS")
print("=" * 60)

for i, chunk in enumerate(chunks, 1):

    print(f"\nChunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print("-" * 60)


# --------------------------------------------------
# 7. Display statistics
# --------------------------------------------------

print("\n--- Chunking Statistics ---")

print(f"Original text length: {len(tesla_text)}")
print(f"Total chunks: {len(chunks)}")

if chunks:
    print(f"Largest chunk: {max(map(len, chunks))} chars")
    print(f"Smallest chunk: {min(map(len, chunks))} chars")
    print(
        f"Average chunk size: "
        f"{sum(map(len, chunks)) / len(chunks):.2f} chars"
    )
