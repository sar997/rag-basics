
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)

tesla_text = """Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."""


# --------------------------------------------------
# 1. CharacterTextSplitter
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. CHARACTER TEXT SPLITTER")
print("=" * 60)

splitter1 = CharacterTextSplitter(
    separator=" ",
    chunk_size=100,
    chunk_overlap=10,
    length_function=len
)

chunks1 = splitter1.split_text(tesla_text)

for i, chunk in enumerate(chunks1, 1):

    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()


# --------------------------------------------------
# 2. RecursiveCharacterTextSplitter
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. RECURSIVE CHARACTER TEXT SPLITTER")
print("=" * 60)

recursive_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],
    chunk_size=100,
    chunk_overlap=10,
    length_function=len
)

chunks2 = recursive_splitter.split_text(tesla_text)

for i, chunk in enumerate(chunks2, 1):

    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()


# --------------------------------------------------
# 3. Compare results
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. SPLITTING STRATEGY COMPARISON")
print("=" * 60)

print(f"Original text length: {len(tesla_text)}")

print("\nCharacterTextSplitter:")
print(f"Total chunks: {len(chunks1)}")
print(f"Largest chunk: {max(map(len, chunks1))}")
print(
    "Oversized chunks:",
    sum(len(chunk) > 100 for chunk in chunks1)
)

print("\nRecursiveCharacterTextSplitter:")
print(f"Total chunks: {len(chunks2)}")
print(f"Largest chunk: {max(map(len, chunks2))}")
print(
    "Oversized chunks:",
    sum(len(chunk) > 100 for chunk in chunks2)
)
