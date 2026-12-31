import os
import re
import time
import random
import logging

from dotenv import load_dotenv
from groq import RateLimitError

load_dotenv()

logger = logging.getLogger(__name__)

MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "6"))

BASE_DELAY = float(
    os.getenv("GROQ_RETRY_BASE_DELAY", "3")
)

MAX_DELAY = float(
    os.getenv("GROQ_RETRY_MAX_DELAY", "120")
)

REQUEST_DELAY = float(
    os.getenv("GROQ_REQUEST_DELAY", "2")
)


def get_retry_delay(error):
    """Extract Groq's suggested retry delay."""

    response = getattr(error, "response", None)

    if response is not None:
        retry_after = response.headers.get("retry-after")

        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass

    match = re.search(
        r"try again in\s+([\d.]+)\s*(ms|s|m)\b",
        str(error),
        re.IGNORECASE
    )

    if match:
        value = float(match.group(1))
        unit = match.group(2).lower()

        if unit == "ms":
            return value / 1000

        if unit == "m":
            return value * 60

        return value

    return None


def invoke_with_retry(llm, messages):
    """Invoke Groq with rate-limit recovery."""

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = llm.invoke(messages)

            if REQUEST_DELAY > 0:
                time.sleep(REQUEST_DELAY)

            return response

        except RateLimitError as error:

            if attempt >= MAX_RETRIES:
                logger.error("Maximum retries exceeded.")
                raise

            suggested_delay = get_retry_delay(error)

            backoff = min(
                BASE_DELAY * (2 ** attempt),
                MAX_DELAY
            )

            delay = max(
                suggested_delay or 0,
                backoff
            )

            # Add jitter to avoid repeated collisions
            delay += random.uniform(0.5, 1.5)

            print(
                f"[Groq Rate Limit] "
                f"Retry {attempt + 1}/{MAX_RETRIES} "
                f"in {delay:.2f} seconds..."
            )

            time.sleep(delay)