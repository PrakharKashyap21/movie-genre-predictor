"""
Text preprocessing for movie plot / description fields.
"""

from __future__ import annotations

import re


def preprocess_text(text: str) -> str:
    """
    Clean and normalize raw text for TF-IDF.

    Steps:
    - Lowercase
    - Remove non-alphanumeric characters (keep spaces)
    - Collapse whitespace
    Stopwords are removed later inside TfidfVectorizer(stop_words='english').
    """
    if text is None:
        return ""
    text = str(text).lower()
    # Keep letters, numbers, and spaces; replace other symbols with space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
