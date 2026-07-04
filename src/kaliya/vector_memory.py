from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kaliya.memory_index import now_iso
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema


class EmbeddingBackend(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class VectorSearchResult:
    chunk_id: int
    score: float
    title: str
    text: str
    source_type: str
    chunk_type: str


class DeterministicEmbeddingBackend:
    def __init__(self, *, model: str = "deterministic-test", dim: int = 16) -> None:
        self._model = model
        self._dim = dim

    @property
    def model(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0 for _ in range(self._dim)]
        words = [word for word in text.lower().split() if word]
        if not words:
            words = [text.lower()]
        for word in words:
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return normalize_vector(vector)


class SentenceTransformersEmbeddingBackend:
    def __init__(
        self,
        *,
        model: str,
        cache_dir: Path,
        device: str = "cpu",
        auto_download: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for local semantic embeddings. "
                'Install it with: pip install -e ".[memory]"'
            ) from exc

        cache_dir.mkdir(parents=True, exist_ok=True)
        local_files_only = not auto_download
        self._model = model
        self._encoder = SentenceTransformer(
            model,
            cache_folder=str(cache_dir),
            device=device,
            local_files_only=local_files_only,
        )
        dim = self._encoder.get_sentence_embedding_dimension()
        self._dim = int(dim)

    @property
    def model(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        values = self._encoder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [normalize_vector([float(item) for item in row]) for row in values]


class VectorMemoryStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize_memory_schema(database_path)

    def store_embedding(self, *, chunk_id: int, model: str, vector: list[float]) -> None:
        normalized = normalize_vector(vector)
        dim = len(normalized)
        now = now_iso()
        with connect_memory_database(self.database_path) as db:
            db.execute(
                """
                insert into memory_embeddings (chunk_id, model, dim, vector_blob, norm, created_at)
                values (?, ?, ?, ?, ?, ?)
                on conflict(chunk_id) do update set
                    model = excluded.model,
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob,
                    norm = excluded.norm,
                    created_at = excluded.created_at
                """,
                (chunk_id, model, dim, pack_vector(normalized), vector_norm(normalized), now),
            )

    def embed_missing_chunks(
        self,
        backend: EmbeddingBackend,
        *,
        batch_size: int = 16,
    ) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        embedded = 0
        while True:
            with connect_memory_database(self.database_path) as db:
                rows = db.execute(
                    """
                    select c.id, c.title, c.text
                    from memory_chunks c
                    left join memory_embeddings e
                        on e.chunk_id = c.id and e.model = ?
                    where e.chunk_id is null
                    order by c.id
                    limit ?
                    """,
                    (backend.model, batch_size),
                ).fetchall()
            if not rows:
                return embedded

            texts = [f"{row['title']}\n{row['text']}".strip() for row in rows]
            vectors = backend.embed_texts(texts)
            if len(vectors) != len(rows):
                raise RuntimeError("Embedding backend returned an unexpected vector count")

            for row, vector in zip(rows, vectors, strict=True):
                if len(vector) != backend.dim:
                    raise RuntimeError("Embedding backend returned a vector with wrong dimension")
                self.store_embedding(chunk_id=int(row["id"]), model=backend.model, vector=vector)
                embedded += 1

    def search(
        self,
        query: str,
        backend: EmbeddingBackend,
        *,
        limit: int = 8,
    ) -> list[VectorSearchResult]:
        if limit <= 0:
            return []
        query_vector = backend.embed_texts([query])[0]
        return self.search_by_vector(query_vector, model=backend.model, limit=limit)

    def search_by_vector(
        self,
        query_vector: list[float],
        *,
        model: str,
        limit: int = 8,
    ) -> list[VectorSearchResult]:
        if limit <= 0:
            return []
        normalized_query = normalize_vector(query_vector)
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                """
                select c.id, c.title, c.text, c.source_type, c.chunk_type, e.vector_blob
                from memory_embeddings e
                join memory_chunks c on c.id = e.chunk_id
                where e.model = ?
                """,
                (model,),
            ).fetchall()

        scored: list[VectorSearchResult] = []
        for row in rows:
            vector = unpack_vector(row["vector_blob"])
            if len(vector) != len(normalized_query):
                continue
            scored.append(
                VectorSearchResult(
                    chunk_id=int(row["id"]),
                    score=cosine_similarity(normalized_query, vector),
                    title=str(row["title"]),
                    text=str(row["text"]),
                    source_type=str(row["source_type"]),
                    chunk_type=str(row["chunk_type"]),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]


def pack_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *[float(item) for item in vector])


def unpack_vector(blob: bytes) -> list[float]:
    if len(blob) % 4 != 0:
        raise ValueError("vector blob length must be divisible by 4")
    count = len(blob) // 4
    return [float(item) for item in struct.unpack(f"<{count}f", blob)]


def vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(item * item for item in vector))


def normalize_vector(vector: list[float]) -> list[float]:
    norm = vector_norm(vector)
    if norm == 0:
        return [0.0 for _item in vector]
    return [float(item) / norm for item in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimension")
    left_norm = vector_norm(left)
    right_norm = vector_norm(right)
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)
