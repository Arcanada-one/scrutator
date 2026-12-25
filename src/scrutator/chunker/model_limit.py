"""The embedding model's own token limit (card 4019b568).

The model reads the first 512 tokens of a text, the two special tokens included; what stands behind
gets no vector. The estimate in ``tokenizer.py`` (words x 1.3) stays the sizing rule of the
strategies. This module counts with the tokenizer of the model itself and cuts what is still too long.
The tokenizer file is pinned by digest: a missing or different file raises, it never falls back to the
estimate. ``SCRUTATOR_MODEL_TOKENIZER_PATH=""`` switches the bound off (tests; never a deployment).
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from scrutator.chunker.splitters import PAGE_ANCHOR_RE
from scrutator.config import settings

# Characters looked at for one cut; doubled while the whole window still fits.
_WINDOW_CHARS = 4096

# Where a cut may go, best first. A cut stands after the match.
_BOUNDARIES = (
    re.compile(r"\n[ \t]*\n"),
    re.compile(r"\n"),
    re.compile(r"[.!?…]\s+|[。！？；]"),
    re.compile(r"\s+"),
    re.compile(r"[,、，/|;]"),
)


class TokenizerUnavailable(RuntimeError):
    """The pinned tokenizer of the embedding model cannot be used."""


@lru_cache(maxsize=4)
def _load(path: str, sha256: str):
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise TokenizerUnavailable(f"tokenizer file cannot be read: {type(exc).__name__}") from None
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise TokenizerUnavailable("tokenizer file does not have the pinned digest")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def enabled() -> bool:
    return bool(settings.model_tokenizer_path)


def require_tokenizer():
    """Load the pinned tokenizer now; raise ``TokenizerUnavailable`` if that is not possible."""
    return _load(settings.model_tokenizer_path, settings.model_tokenizer_sha256)


def chunker_id() -> str:
    """Names the cut rule and the tokenizer: stored on every bounded chunk."""
    return f"model512:{settings.model_tokenizer_sha256[:12]}"


def count_identity() -> str:
    """Names everything that decides how many chunks a book request makes. A sender that counts them with this code
    sends it, and ``ingest_book_package`` refuses another one. It changes with any change of the files it reads."""
    package = Path(__file__).resolve().parent
    files = [*sorted(package.glob("*.py")), package.parent / "search" / "book_ingest.py"]
    digest = hashlib.sha256(f"{settings.model_tokenizer_sha256}:{settings.embedding_model_max_tokens}".encode())
    for path in files:
        digest.update(f"\0{path.name}\0".encode() + path.read_bytes())
    return f"book-count1:{digest.hexdigest()[:24]}"


def model_tokens(text: str) -> int:
    """Tokens the embedding model sees for this text, special tokens included."""
    return len(require_tokenizer().encode(text).ids)


def _outside_anchor(text: str, start: int, end: int) -> int:
    """Move a cut out of a page anchor."""
    for match in PAGE_ANCHOR_RE.finditer(text, max(start, end - 64), min(len(text), end + 64)):
        if match.start() < end < match.end():
            return match.start() if match.start() > start else match.end()
    return end


def _boundary(text: str, start: int, end: int) -> int:
    """The best place to cut in the second half of ``text[start:end]``, else ``end``."""
    low = start + (end - start) // 2
    for pattern in _BOUNDARIES:
        ends = [match.end() for match in pattern.finditer(text, low, end)]
        if ends:
            return ends[-1]
    return end


def _first_cut(text: str, start: int, limit: int) -> int:
    """End of the next piece that starts at ``start``: the rest of the text if it fits."""
    tokenizer = require_tokenizer()
    window = _WINDOW_CHARS
    while True:
        piece = text[start : start + window]
        encoding = tokenizer.encode(piece)
        if len(encoding.ids) > limit:
            break
        if start + window >= len(text):
            return len(text)
        window *= 2
    # Special tokens have the offset (0, 0); the largest end among the first ``limit`` tokens is the
    # longest prefix that can fit. The prefix is counted again below: counts of parts do not add up.
    end = start + (max((stop for _, stop in encoding.offsets[: limit - 1]), default=0) or 1)
    end = _outside_anchor(text, start, _boundary(text, start, end))
    while len(tokenizer.encode(text[start:end]).ids) > limit:
        shorter = _outside_anchor(text, start, start + (end - start) * 9 // 10)
        if not start < shorter < end:
            shorter = end - 1
        if shorter <= start:
            raise ValueError("one character or page anchor is longer than the model limit")
        end = shorter
    return end


def split_to_model_limit(text: str) -> list[str]:
    """Slices of ``text`` in order, each within the model limit; together they are the text.

    No overlap. A tail of white space only is dropped.
    """
    if not enabled():
        return [text]
    limit = settings.embedding_model_max_tokens
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = _first_cut(text, start, limit)
        if text[start:end].strip() or not pieces:
            pieces.append(text[start:end])
        start = end
    return pieces or [text]
