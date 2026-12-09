"""ETL step 4: cut the texts into chunks and turn each chunk into a vector
-> data/index/chunks.jsonl (the chunks) + data/index/embeddings.npy (one vector per chunk)

Why chunks: a whole plot is too long to compare with a short question, and the LLM should
get only the relevant parts. A chunk is ~180 words, cut at sentence ends. Neighbour chunks
share one sentence, so a fact on the border is not lost.

Run:  python -m etl.build_index          (takes ~10 minutes on a CPU)
"""
import json
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from movierag import config

MAX_WORDS = 180  # chunk size
OVERLAP_SENTENCES = 1  # sentences repeated at the start of the next chunk
# a sentence ends with . ! or ? followed by a space and a capital letter / digit / quote
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def chunk_text(text: str) -> list[str]:
    """Split a text into chunks of ~MAX_WORDS words, only at sentence ends."""
    sentences = [s for p in text.split("\n") for s in SENTENCE_RE.split(p.strip()) if s]
    chunks, current = [], []
    for sentence in sentences:
        current.append(sentence)
        if sum(len(s.split()) for s in current) >= MAX_WORDS:  # the chunk is full
            chunks.append(" ".join(current))
            # the next chunk starts with the last sentence ([-0:] would keep everything, hence the check)
            current = current[-OVERLAP_SENTENCES:] if OVERLAP_SENTENCES else []
    if current and (not chunks or len(current) > OVERLAP_SENTENCES):  # the rest (if not only the overlap)
        chunks.append(" ".join(current))
    return chunks


def main():
    films = {f["qid"]: f for f in json.loads(config.FILMS_JSON.read_text(encoding="utf-8"))}
    chunks = []
    for line in config.PLOTS_JSONL.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        film = films.get(row["qid"])
        if not film:
            continue
        for section in ("lead", "plot"):
            for i, text in enumerate(chunk_text(row.get(section, ""))):
                chunks.append({
                    "id": f"{row['qid']}-{section}-{i}",  # e.g. "Q25188-plot-3": film, section, position
                    "qid": row["qid"],
                    "title": film["title"],
                    "year": film.get("year"),
                    "section": "summary" if section == "lead" else "plot",
                    "text": text,
                    "poster": row.get("poster"),
                    "url": "https://en.wikipedia.org/wiki/" + film["wikipedia_title"].replace(" ", "_"),
                })
    print(f"{len(chunks)} chunks from {len({c['qid'] for c in chunks})} films")

    # The embedding model turns a text into 384 numbers; similar meaning -> similar numbers.
    model = SentenceTransformer(config.EMBED_MODEL)
    # Each chunk gets a header with the film's name: a plot chunk often never says which film it is.
    texts = [f"{c['title']} ({c['year']}) - {c['section']}: {c['text']}" for c in chunks]
    # normalize: all vectors get length 1, so at search time a dot product = cosine similarity
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    config.CHUNKS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    np.save(config.EMBEDDINGS_NPY, vectors.astype(np.float32))  # row i = vector of chunk i
    with config.CHUNKS_JSONL.open("w", encoding="utf-8") as out:  # line i = chunk i
        for c in chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Saved {vectors.shape} embeddings with {config.EMBED_MODEL}")


if __name__ == "__main__":
    main()
