"""Convert a WikiText raw Parquet shard to one prose passage per article.

Run from the project root:
    python -m manifolds.prepare_wikitext --input path/to/train.parquet --output data/prose.jsonl

PyArrow is needed only for this conversion: python -m pip install pyarrow
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Iterable, Iterator

from .data import normalize_prose


ARTICLE_TITLE = re.compile(r"^=\s+([^=\s].*?)\s+=$")
TOKENIZED_PUNCTUATION = re.compile(r"\s*@([.,-])@\s*")
SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext"


def read_parquet_lines(path: Path) -> Iterator[str]:
    """Read only the text column, preserving row order and article boundaries."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "Install the Parquet reader first: python -m pip install pyarrow"
        ) from error
    with parquet.ParquetFile(path) as source:
        if "text" not in source.schema_arrow.names:
            raise ValueError("Expected the WikiText Parquet column named 'text'.")
        for batch in source.iter_batches(batch_size=1024, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if text is not None:
                    if not isinstance(text, str):
                        raise ValueError("WikiText's text column must contain strings.")
                    yield from text.splitlines()


def iter_articles(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Use single-equals article titles; skip subsection headings and list markup."""
    title = None
    paragraphs = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        heading = ARTICLE_TITLE.fullmatch(line)
        if heading:
            if title is not None and paragraphs:
                yield title, " ".join(paragraphs)
            title, paragraphs = heading.group(1).strip(), []
        elif title is not None:
            if line.startswith("=") and line.endswith("="):
                continue
            if line.startswith(("* ", "# ", "|", "{|", "}")):
                continue
            paragraphs.append(line)
    if title is not None and paragraphs:
        yield title, " ".join(paragraphs)


def prepare_passages(
    lines: Iterable[str],
    *,
    max_articles: int,
    min_characters: int,
    max_characters: int,
    seed: int,
) -> list[dict]:
    """Keep at most one bounded, complete-word prefix from each source article."""
    if max_articles < 1 or not 0 < min_characters <= max_characters:
        raise ValueError(
            "Require max-articles > 0 and 0 < min-characters <= max-characters."
        )
    passages = {}
    seen_texts = set()
    for title, body in iter_articles(lines):
        text = normalize_prose(TOKENIZED_PUNCTUATION.sub(r"\1", body))
        if len(text) > max_characters:
            boundary = text.rfind(" ", 0, max_characters + 1)
            text = text[:boundary] if boundary > 0 else ""
        if len(text) < min_characters or title in passages or text in seen_texts:
            continue
        passages[title] = {
            "id": f"wikitext:{title}",
            "title": title,
            "source": SOURCE,
            "text": text,
        }
        seen_texts.add(text)
    if not passages:
        raise ValueError(
            "No eligible articles found. Use WikiText's raw variant and check the length limits."
        )
    # Sampling is stable if the source's article order changes.
    selected_titles = sorted(passages)
    random.Random(seed).shuffle(selected_titles)
    return [passages[title] for title in selected_titles[:max_articles]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="WikiText raw Parquet shard."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New JSONL corpus file."
    )
    parser.add_argument("--max-articles", type=int, default=200)
    parser.add_argument("--min-characters", type=int, default=600)
    parser.add_argument("--max-characters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        passages = prepare_passages(
            read_parquet_lines(args.input),
            max_articles=args.max_articles,
            min_characters=args.min_characters,
            max_characters=args.max_characters,
            seed=args.seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            for passage in passages:
                output.write(json.dumps(passage, ensure_ascii=False) + "\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(passages)} distinct article passages to {args.output}")
    print(
        "Next: bash manifolds/run_word_wrap.sh ouro",
        args.output,
        "results/ouro-wikitext",
    )


if __name__ == "__main__":
    main()
