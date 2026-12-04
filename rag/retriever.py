"""Embedding, vector storage (ChromaDB) and passage retrieval.

    from rag.ingestion import load_document
    from rag.retriever import Retriever

    retriever = Retriever()                       # persists to ./.chroma
    retriever.add_chunks(load_document("policy.pdf"))
    hits = retriever.search("What is the late fee?", k=3)
    # -> [{"id", "doc_id", "text", "source", "page", "score", "rank", ...}, ...]

The returned dicts can be passed straight to ``rag.pipeline.generate_answer``.

Search methods (proposal §2.2):
  * "dense":  all-MiniLM-L6-v2 embeddings, cosine similarity in ChromaDB.
  * "bm25":   Okapi BM25 keyword search over the same stored chunks.
  * "hybrid": reciprocal rank fusion (RRF) of the dense and BM25 rankings.

Every hit carries a ``score`` (higher = better). Hybrid hits also carry the
underlying ``dense_score`` and ``bm25_score`` so the abstention step can use
them as confidence signals.
"""

from __future__ import annotations

import os
import re

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_PERSIST_DIR = os.getenv("CHROMA_DIR", ".chroma")
DEFAULT_COLLECTION = "askmydocs"
RRF_K = 60  # standard constant from Cormack et al. (2009)

SEARCH_METHODS = ("dense", "bm25", "hybrid")


class DocumentNotFound(LookupError):
    """Raised when a search is restricted to a document that is not indexed."""


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model. Loaded lazily on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 200,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


# --------------------------------------------------------------------------
# BM25 helpers
# --------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or "
    "that the this to was were what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with a small stopword list removed."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


# --------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------

class Retriever:
    def __init__(
        self,
        persist_dir: str | None = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedder=None,
        client=None,
    ):
        """
        persist_dir: folder for the ChromaDB files; ``None`` keeps everything
            in memory (handy for tests and evaluation runs).
        embedder: any object with ``embed_documents`` and ``embed_query``.
            Defaults to all-MiniLM-L6-v2.
        """
        import chromadb

        if client is None:
            client = (
                chromadb.PersistentClient(path=persist_dir)
                if persist_dir
                else chromadb.EphemeralClient()
            )
        self.client = client
        self.embedder = embedder or SentenceTransformerEmbedder()
        # We supply embeddings ourselves, so Chroma's own embedding function is
        # disabled (it would otherwise download a second model).
        self.collection = client.get_or_create_collection(
            collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_cache: dict = {}

    # ---- indexing --------------------------------------------------------

    def add_chunks(self, chunks: list[dict]) -> int:
        """Embed and store chunks produced by ``rag.ingestion.load_document``.

        Re-adding a document with the same strategy replaces its old chunks.
        """
        if not chunks:
            return 0
        for doc_id, strategy in {(c["doc_id"], c["strategy"]) for c in chunks}:
            self.collection.delete(where=_where(doc_id=doc_id, strategy=strategy))

        embeddings = self.embedder.embed_documents([c["text"] for c in chunks])
        self.collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=[_to_metadata(c) for c in chunks],
        )
        self._bm25_cache.clear()
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})
        self._bm25_cache.clear()

    def list_documents(self) -> list[dict]:
        """One entry per indexed document: doc_id, source, chunk count, strategies."""
        docs: dict[str, dict] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            entry = docs.setdefault(
                meta["doc_id"],
                {"doc_id": meta["doc_id"], "source": meta["source"], "chunks": 0, "strategies": set()},
            )
            entry["chunks"] += 1
            entry["strategies"].add(meta["strategy"])
        for entry in docs.values():
            entry["strategies"] = sorted(entry["strategies"])
        return sorted(docs.values(), key=lambda d: d["source"].lower())

    def has_document(self, doc_id: str) -> bool:
        return bool(self.collection.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def get_chunks(self, doc_id: str | None = None, strategy: str | None = None) -> list[dict]:
        """All stored chunks (optionally for one document/strategy), in order."""
        result = self.collection.get(
            where=_where(doc_id=doc_id, strategy=strategy),
            include=["documents", "metadatas"],
        )
        chunks = [
            _from_record(cid, text, meta)
            for cid, text, meta in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(chunks, key=lambda c: (c["doc_id"], c["strategy"], c["chunk_index"]))

    # ---- search ----------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        doc_id: str | None = None,
        strategy: str | None = None,
        method: str = "dense",
    ) -> list[dict]:
        """Return the top-``k`` chunks for ``query``, best first.

        doc_id / strategy restrict the search to one document and/or one
        chunking strategy. If a document was indexed with both strategies,
        pass ``strategy`` so the same text is not returned twice.
        """
        if method not in SEARCH_METHODS:
            raise ValueError(f"Unknown method '{method}'. Use one of: {SEARCH_METHODS}")
        if not query.strip() or k < 1:
            return []
        if doc_id is not None and not self.has_document(doc_id):
            raise DocumentNotFound(doc_id)

        if method == "dense":
            hits = self._dense(query, k, doc_id, strategy)
        elif method == "bm25":
            hits = self._bm25(query, k, doc_id, strategy)
        else:
            hits = self._hybrid(query, k, doc_id, strategy)

        for rank, hit in enumerate(hits, start=1):
            hit["rank"] = rank
            hit["method"] = method
        return hits

    def _dense(self, query, k, doc_id, strategy) -> list[dict]:
        where = _where(doc_id=doc_id, strategy=strategy)
        available = len(self.collection.get(where=where, include=[])["ids"])
        if available == 0:
            return []
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, available),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for cid, text, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hit = _from_record(cid, text, meta)
            hit["score"] = 1.0 - dist  # cosine similarity
            hits.append(hit)
        return hits

    def _bm25(self, query, k, doc_id, strategy) -> list[dict]:
        from rank_bm25 import BM25Okapi

        key = (doc_id, strategy)
        if key not in self._bm25_cache:
            chunks = self.get_chunks(doc_id, strategy)
            index = BM25Okapi([tokenize(c["text"]) or [""] for c in chunks]) if chunks else None
            self._bm25_cache[key] = (chunks, index)
        chunks, index = self._bm25_cache[key]
        if index is None:
            return []

        scores = index.get_scores(tokenize(query))
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
        hits = []
        for i in order:
            hit = dict(chunks[i])
            hit["score"] = float(scores[i])
            hits.append(hit)
        return hits

    def _hybrid(self, query, k, doc_id, strategy, pool: int = 20) -> list[dict]:
        depth = max(pool, k)
        dense = self._dense(query, depth, doc_id, strategy)
        sparse = self._bm25(query, depth, doc_id, strategy)

        fused: dict[str, dict] = {}
        for ranking, label in ((dense, "dense"), (sparse, "bm25")):
            for rank, hit in enumerate(ranking, start=1):
                entry = fused.setdefault(hit["id"], {**hit, "score": 0.0})
                entry["score"] += 1.0 / (RRF_K + rank)
                entry[f"{label}_score"] = hit["score"]
                entry[f"{label}_rank"] = rank
        return sorted(fused.values(), key=lambda h: h["score"], reverse=True)[:k]


# --------------------------------------------------------------------------
# Convenience function matching rag.api.retrieve_chunks
# --------------------------------------------------------------------------

_default_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    """Shared Retriever backed by the on-disk store (created on first use)."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever()
    return _default_retriever


def retrieve_chunks(
    *,
    query: str,
    document_id: str | None = None,
    k: int = 5,
    method: str = "dense",
    strategy: str | None = None,
) -> list[dict]:
    """Same keyword signature as ``rag.api.retrieve_chunks``.

    Raises ``DocumentNotFound`` if ``document_id`` is not indexed.
    """
    return get_retriever().search(query, k=k, doc_id=document_id, strategy=strategy, method=method)


# --------------------------------------------------------------------------
# Chroma metadata helpers (Chroma metadata values cannot be None)
# --------------------------------------------------------------------------

_META_KEYS = ("doc_id", "source", "page", "page_end", "section", "chunk_index", "strategy")


def _to_metadata(chunk: dict) -> dict:
    return {key: chunk[key] for key in _META_KEYS if chunk.get(key) is not None}


def _from_record(chunk_id: str, text: str, meta: dict) -> dict:
    chunk = {"id": chunk_id, "text": text}
    chunk.update(meta)
    return chunk


def _where(**filters) -> dict | None:
    clauses = [{key: value} for key, value in filters.items() if value is not None]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
