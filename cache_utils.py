import os
import hashlib
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(
    os.getenv(
        "MULTIMODAL_CACHE_DIR",
        "output/multimodal/cache"
    )
)


def generate_cache_key(content, namespace=""):
    """Generate a unique hash for content."""

    if isinstance(content, str):
        content = content.encode("utf-8")

    return hashlib.sha256(
        namespace.encode("utf-8") + b"\0" + content
    ).hexdigest()


def get_cached_summary(category, cache_key):

    cache_file = (
        CACHE_DIR / category / f"{cache_key}.txt"
    )

    if cache_file.exists():
        print(f"[Cache Hit] {category}: {cache_key[:12]}")
        return cache_file.read_text(encoding="utf-8")

    return None


def save_cached_summary(category, cache_key, summary):

    cache_folder = CACHE_DIR / category
    cache_folder.mkdir(parents=True, exist_ok=True)

    cache_file = cache_folder / f"{cache_key}.txt"

    temp_file = cache_file.with_suffix(".tmp")
    temp_file.write_text(summary, encoding="utf-8")
    temp_file.replace(cache_file)

    print(f"[Cache Saved] {category}: {cache_key[:12]}")