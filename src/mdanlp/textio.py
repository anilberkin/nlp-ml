"""Reading text files whose encoding is unknown (old PDF extractions, Windows exports)."""

from pathlib import Path

_ENCODINGS = ("utf-8-sig", "cp1252")


def decode_bytes(raw: bytes) -> str:
    for enc in _ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")  # never fails


def read_text(path: Path) -> str:
    """Read a text file as UTF-8, falling back to cp1252 and latin-1. Never raises on decoding."""
    return decode_bytes(Path(path).read_bytes())
