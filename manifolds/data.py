"""Build implicit-width prose continuations and label tokenizer character offsets.

Run ``python -m manifolds.data --help`` from the repository root.  The resulting
JSONL contains raw wrapped prose, with no instruction, chat template, or explicit
width in the model input.  Model-specific tokenization happens later; pass its
complete, untruncated ``offset_mapping`` to :func:`annotate_tokens`.

Character positions are Python Unicode code-point positions, not UTF-8 bytes or
display columns.  Spaces count as characters.  Whitespace is normalized before
wrapping, and words (including hyphenated words) are never split.  Consequently,
a word longer than the requested width occupies an over-width line by itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Iterable, Sequence

from .io import replace_file


DEFAULT_WIDTHS = tuple(range(15, 151, 5))


def normalize_prose(text: str) -> str:
    """Collapse all whitespace to single spaces without changing word content."""
    if not isinstance(text, str):
        raise TypeError("Document text must be a string.")
    return " ".join(text.split())


def parse_widths(value: str) -> tuple[int, ...]:
    """Parse comma-separated widths or an inclusive ``start:stop:step`` range."""
    try:
        if ":" in value:
            parts = value.split(":")
            if len(parts) != 3:
                raise ValueError("Ranges must have start:stop:step format.")
            start, stop, step = (int(part) for part in parts)
            if start < 1 or stop < start or step < 1:
                raise ValueError("Ranges require 1 <= start <= stop and step > 0.")
            widths = tuple(range(start, stop + 1, step))
        else:
            widths = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise ValueError(f"Invalid widths {value!r}: {error}") from error
    if not widths or any(width < 1 for width in widths):
        raise ValueError("Every wrap width must be a positive integer.")
    if len(set(widths)) != len(widths):
        raise ValueError("Wrap widths must not contain duplicates.")
    return widths


def wrap_prose(text: str, width: int) -> str:
    """Greedily wrap at whitespace boundaries, allowing an exact-width fill."""
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("Wrap width must be a positive integer.")
    words = normalize_prose(text).split()
    lines: list[str] = []
    current_words: list[str] = []
    current_length = 0
    for word in words:
        proposed_length = current_length + (1 if current_words else 0) + len(word)
        if current_words and proposed_length > width:
            lines.append(" ".join(current_words))
            current_words = []
            current_length = 0
        current_length += (1 if current_words else 0) + len(word)
        current_words.append(word)
    if current_words:
        lines.append(" ".join(current_words))
    return "\n".join(lines)


def _truncate_document(text: str, max_characters: int) -> str:
    """Keep complete words in a prefix bounded by ``max_characters``."""
    if len(text) <= max_characters:
        return text
    boundary = text.rfind(" ", 0, max_characters + 1)
    if boundary < 1:
        raise ValueError(
            "A document starts with a word longer than --max-characters; "
            "increase the limit rather than splitting that word."
        )
    return text[:boundary]


def _read_corpus(path: Path) -> Iterable[tuple[str | None, str]]:
    """Read paragraphs from TXT or ``{id, text}`` objects from JSONL."""
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON.") from error
                if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                    raise ValueError(
                        f"{path}:{line_number}: expected an object with string text."
                    )
                explicit_id = item.get("id")
                if explicit_id is not None and not isinstance(explicit_id, str):
                    raise ValueError(
                        f"{path}:{line_number}: id must be a string when supplied."
                    )
                if explicit_id == "":
                    raise ValueError(f"{path}:{line_number}: id must not be empty.")
                yield explicit_id, item["text"]
    else:
        contents = path.read_text(encoding="utf-8-sig")
        for paragraph in re.split(r"\n\s*\n", contents.replace("\r\n", "\n")):
            if paragraph.strip():
                yield None, paragraph


def build_dataset(
    corpus: str | Path,
    *,
    widths: Sequence[int] = DEFAULT_WIDTHS,
    max_documents: int = 200,
    seed: int = 42,
    max_characters: int = 1600,
) -> list[dict[str, Any]]:
    """Create deterministic records with duplicate-safe document identities.

    ``document_id`` hashes the normalized, bounded prose actually used.  This
    deduplicates both whitespace variants and documents sharing the same retained
    prefix.  Every width of a document must later be assigned to the same split
    using this ID.  Optional corpus IDs are checked for uniqueness but do not
    replace the content-derived identity.
    """
    if max_documents < 1 or max_characters < 1:
        raise ValueError("max_documents and max_characters must be positive.")
    widths = tuple(widths)
    if not widths or any(
        isinstance(width, bool) or not isinstance(width, int) or width < 1
        for width in widths
    ):
        raise ValueError("Every wrap width must be a positive integer.")
    if len(set(widths)) != len(widths):
        raise ValueError("Wrap widths must not contain duplicates.")

    explicit_ids: set[str] = set()
    documents: dict[str, str] = {}
    for explicit_id, raw_text in _read_corpus(Path(corpus)):
        if explicit_id is not None:
            if explicit_id in explicit_ids:
                raise ValueError(f"Duplicate explicit document id: {explicit_id!r}.")
            explicit_ids.add(explicit_id)
        text = normalize_prose(raw_text)
        if not text:
            continue
        text = _truncate_document(text, max_characters)
        document_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
        documents.setdefault(document_id, text)
    if not documents:
        raise ValueError(f"The corpus {corpus} contains no nonempty documents.")

    # Sort before shuffling so reordering a corpus file cannot change the sample.
    document_ids = sorted(documents)
    random.Random(seed).shuffle(document_ids)
    selected_ids = document_ids[:max_documents]
    return [
        {
            "example_id": f"{document_id}:w{width}",
            "document_id": document_id,
            "width": width,
            "text": wrap_prose(documents[document_id], width),
        }
        for document_id in selected_ids
        for width in widths
    ]


def annotate_tokens(
    text: str,
    offsets: Iterable[Sequence[int]],
    width: int,
) -> list[dict[str, Any]]:
    """Annotate complete tokenizer offsets without retokenizing or guessing.

    A token's ``char_count`` includes all characters through its exclusive end
    offset.  ``previous_line_length`` is the realized length of the most recently
    completed line, not the requested ``wrap_width``.  ``completed_lines`` counts
    newlines through that endpoint.  Newline-containing spans and ``(0, 0)``
    special tokens are excluded by ``valid_for_geometry``.  Overlapping monotonic
    spans are accepted for tokenizers that emit multiple pieces for one Unicode
    character.  Only the last non-special token sharing an end offset has
    ``completes_character=True``; earlier byte pieces are excluded from geometry
    and word/newline endpoint labels.  Their raw ``char_count`` is retained.
    Reversed, out-of-bounds, and truncated mappings raise errors.

    ``next_is_newline`` describes the next *character* at a completed endpoint,
    not the next token ID; incomplete byte pieces always have this label false.
    At a complete word boundary, ``next_word_length`` skips intervening whitespace
    and measures the next word, while ``next_word_overflows`` includes its single
    separating space.  These labels are absent (``None``) inside words, after
    whitespace, and at document end.  Words are defined by whitespace boundaries.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("Wrap width must be a positive integer.")

    counts = [0]
    completed = [0]
    previous_lengths: list[int | None] = [None]
    for character in text:
        is_newline = character == "\n"
        counts.append(0 if is_newline else counts[-1] + 1)
        completed.append(completed[-1] + int(is_newline))
        previous_lengths.append(counts[-2] if is_newline else previous_lengths[-1])

    annotations: list[dict[str, Any]] = []
    last_start = last_end = 0
    for token_index, offset in enumerate(offsets):
        try:
            raw_start, raw_end = offset
            if isinstance(raw_start, bool) or isinstance(raw_end, bool):
                raise TypeError("Boolean offsets are not positions.")
            start, end = operator.index(raw_start), operator.index(raw_end)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Token {token_index} must have two integer offsets."
            ) from error
        special = start == end == 0
        if not 0 <= start <= end <= len(text):
            raise ValueError(
                f"Token {token_index} has invalid offsets ({start}, {end})."
            )
        if not special:
            if start == end:
                raise ValueError(f"Token {token_index} has an empty non-special span.")
            if start < last_start or end < last_end:
                raise ValueError(f"Token {token_index} has non-monotonic offsets.")
            last_start, last_end = start, end

        contains_newline = "\n" in text[start:end]
        at_word_end = (
            not special
            and end > 0
            and not text[end - 1].isspace()
            and (end == len(text) or text[end].isspace())
        )
        next_word_length: int | None = None
        next_word_overflows: bool | None = None
        if at_word_end:
            next_start = end
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            next_end = next_start
            while next_end < len(text) and not text[next_end].isspace():
                next_end += 1
            if next_end > next_start:
                next_word_length = next_end - next_start
                separator_length = int(counts[end] > 0)
                next_word_overflows = (
                    counts[end] + separator_length + next_word_length > width
                )

        annotations.append(
            {
                "token_index": token_index,
                "start": start,
                "end": end,
                "char_count": counts[end],
                "previous_line_length": previous_lengths[end],
                "wrap_width": width,
                "completed_lines": completed[end],
                "contains_newline": contains_newline,
                "is_special": special,
                "completes_character": not special,
                "valid_for_geometry": not special and not contains_newline,
                "next_is_newline": not special
                and end < len(text)
                and text[end] == "\n",
                "at_word_end": at_word_end,
                "next_word_length": next_word_length,
                "next_word_overflows": next_word_overflows,
            }
        )
    if text and last_end != len(text):
        raise ValueError(
            f"Offset mapping ends at {last_end}, but text has {len(text)} characters. "
            "Provide complete token offsets without truncation."
        )
    # Byte-fallback tokenizers can map multiple token pieces to one character.
    # At the earlier pieces the model has not yet consumed that whole character,
    # even though the tokenizer reports the same exclusive character offset.
    completed_endpoints: set[int] = set()
    for row in reversed(annotations):
        if row["is_special"]:
            continue
        if row["end"] in completed_endpoints:
            row["completes_character"] = False
            row["valid_for_geometry"] = False
            row["at_word_end"] = False
            row["next_is_newline"] = False
            row["next_word_length"] = None
            row["next_word_overflows"] = None
        completed_endpoints.add(row["end"])
    return annotations


def _write_jsonl(records: Iterable[dict[str, Any]], output: Path) -> None:
    """Replace the requested output only after every JSONL row is written."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        replace_file(temporary_path, output)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="TXT paragraphs or JSONL objects with text and optional id.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination JSONL dataset."
    )
    parser.add_argument(
        "--widths",
        default="15:150:5",
        help="Inclusive start:stop:step range or comma-separated widths.",
    )
    parser.add_argument("--max-documents", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-characters",
        type=int,
        default=1600,
        help="Maximum complete-word source prefix per document.",
    )
    args = parser.parse_args(argv)
    try:
        records = build_dataset(
            args.corpus,
            widths=parse_widths(args.widths),
            max_documents=args.max_documents,
            seed=args.seed,
            max_characters=args.max_characters,
        )
        _write_jsonl(records, args.output)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    document_count = len({record["document_id"] for record in records})
    print(
        f"Wrote {len(records)} examples from {document_count} unique documents to {args.output}."
    )


if __name__ == "__main__":
    main()
