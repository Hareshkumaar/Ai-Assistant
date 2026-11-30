"""Optimized per-user local RAG service using BAAI/bge-small-en-v1.5 embeddings and incremental FAISS."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

from dotenv import load_dotenv

from backend.firebase_service import db

load_dotenv(override=True)

_BASE_DIR = Path(__file__).resolve().parent.parent
_RAG_ROOT = (
    Path("/tmp/ai_voice_agent_rag")
    if os.getenv("VERCEL")
    else _BASE_DIR / ".data" / "rag"
)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()

_RAG_LOCK = threading.RLock()
_EMBED_LOCK = threading.Lock()
_EMBEDDER: Any = None
# In-memory cache: user_id -> (udir_str, docs_list, chunks_list, faiss_index_or_None)
_USER_CACHE: dict[str, tuple[str, list[dict[str, Any]], list[dict[str, Any]], Any]] = {}


def _vector_stack_available() -> bool:
    if os.getenv("VERCEL") and os.getenv("VERCEL_LOCAL_EMBEDDINGS") != "1":
        return False
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _get_hf_token() -> str:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    if not token or token.lower().startswith(("your_", "hf_your", "placeholder")):
        return ""
    return token


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def _hf_embed_texts(texts: list[str]) -> Optional[list[list[float]]]:
    """Call Hugging Face Router feature-extraction for BAAI/bge-small-en-v1.5 (pure stdlib)."""
    token = _get_hf_token()
    if not token or not texts:
        return None

    url = f"https://router.huggingface.co/hf-inference/models/{_EMBEDDING_MODEL}/pipeline/feature-extraction"
    all_vecs: list[list[float]] = []

    for start in range(0, len(texts), 32):
        batch_texts = texts[start : start + 32]
        body = json.dumps({"inputs": batch_texts}).encode("utf-8")
        raw_resp = None
        for attempt in range(2):
            req = Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urlopen(req, timeout=20) as resp:
                    raw_resp = json.loads(resp.read().decode("utf-8"))
                break
            except HTTPError as exc:
                if exc.code in (503, 529) and attempt == 0:
                    time.sleep(1.5)
                    continue
                print(f"[rag] HF Router HTTP {exc.code} for {_EMBEDDING_MODEL}", flush=True)
                return None
            except Exception as exc:
                print(f"[rag] HF Router error: {type(exc).__name__}", flush=True)
                return None

        if not isinstance(raw_resp, list) or len(raw_resp) != len(batch_texts):
            return None

        for item in raw_resp:
            if isinstance(item, list) and item and isinstance(item[0], list):
                dim = len(item[0])
                n_tok = len(item)
                pooled = [sum(tok[d] for tok in item) / n_tok for d in range(dim)]
                all_vecs.append(_l2_normalize([float(x) for x in pooled]))
            elif isinstance(item, list):
                all_vecs.append(_l2_normalize([float(x) for x in item]))
            else:
                return None
    return all_vecs


def get_embedding_model_name() -> str:
    return _EMBEDDING_MODEL


def _get_embedder() -> Any:
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER

    with _EMBED_LOCK:
        if _EMBEDDER is not None:
            return _EMBEDDER

        from sentence_transformers import SentenceTransformer

        try:
            _EMBEDDER = SentenceTransformer(_EMBEDDING_MODEL, local_files_only=True, device="cpu")
        except Exception:
            _EMBEDDER = SentenceTransformer(_EMBEDDING_MODEL, device="cpu")
        return _EMBEDDER


def warmup_embedder() -> None:
    """Pre-load BAAI/bge-small-en-v1.5 into memory when the vector stack is installed."""
    if not _vector_stack_available():
        return
    try:
        emb = _get_embedder()
        _encode_texts(emb, ["warmup"])
    except Exception:
        pass


def _encode_texts(embedder: Any, texts: list[str]):
    import numpy as np
    import torch

    with torch.inference_mode():
        vectors = embedder.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return np.asarray(vectors, dtype="float32")


def _safe_user_id(user_id: str) -> str:
    safe_id = "".join(ch for ch in user_id if ch.isalnum() or ch in ("_", "-"))
    if not safe_id:
        raise ValueError("Invalid user ID.")
    return safe_id


def _user_dir(user_id: str) -> Path:
    path = _RAG_ROOT / _safe_user_id(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)

    if ext in (".txt", ".md", ".csv", ".json", ".log", ".py", ".yaml", ".yml"):
        return raw_bytes.decode("utf-8", errors="replace")

    raise ValueError("Unsupported file type. Upload PDF, TXT, MD, CSV, or JSON files.")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 120) -> list[str]:
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = cleaned.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _sync_rag_docs_batch(
    safe_id: str,
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]], list[str]]],
    vectors_by_doc: Optional[dict[str, list[list[float]]]] = None,
) -> None:
    """Batch-persist newly uploaded RAG docs, chunk texts, and compact vectors into Firestore in 1 RPC."""
    try:
        parent_ref = db.collection("user_rag").document(safe_id)
        if hasattr(db, "batch"):
            batch = db.batch()
            batch.set(parent_ref, {"updated_at": time.time()}, merge=True)
            for doc_meta, chunk_dicts, _ in prepared:
                payload: dict[str, Any] = {**doc_meta, "chunk_texts": [c["text"] for c in chunk_dicts]}
                dvecs = (vectors_by_doc or {}).get(doc_meta["id"])
                if dvecs and len(dvecs) == len(chunk_dicts) and len(dvecs) <= 150:
                    payload["chunk_vectors"] = dvecs
                batch.set(parent_ref.collection("docs").document(doc_meta["id"]), payload)
            batch.commit()
        else:
            parent_ref.set({"updated_at": time.time()}, merge=True)
            for doc_meta, chunk_dicts, _ in prepared:
                payload = {**doc_meta, "chunk_texts": [c["text"] for c in chunk_dicts]}
                dvecs = (vectors_by_doc or {}).get(doc_meta["id"])
                if dvecs and len(dvecs) == len(chunk_dicts) and len(dvecs) <= 150:
                    payload["chunk_vectors"] = dvecs
                parent_ref.collection("docs").document(doc_meta["id"]).set(payload)
    except Exception:
        pass


def _delete_rag_doc_from_db(safe_id: str, doc_id: str) -> None:
    try:
        db.collection("user_rag").document(safe_id).collection("docs").document(doc_id).delete()
    except Exception:
        pass


def _hydrate_store_from_db(user_id: str, safe_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    """Restore a user's RAG docs from Firestore (FAISS locally or float vectors on serverless)."""
    try:
        snaps = list(db.collection("user_rag").document(safe_id).collection("docs").stream())
    except Exception:
        return [], [], None

    if not snaps:
        return [], [], None

    records = [s.to_dict() or {} for s in snaps]
    records.sort(key=lambda r: float(r.get("uploaded_at", 0) or 0))

    docs: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    serverless_vecs: list[list[float]] = []
    all_have_vectors = True

    for rec in records:
        doc_id = rec.get("id")
        if not doc_id:
            continue
        texts = [t for t in (rec.get("chunk_texts") or []) if isinstance(t, str) and t]
        docs.append(
            {
                "id": doc_id,
                "filename": rec.get("filename", "document"),
                "chunks": len(texts) if texts else int(rec.get("chunks", 0)),
                "uploaded_at": rec.get("uploaded_at", 0),
            }
        )
        for idx, piece in enumerate(texts):
            chunks.append(
                {
                    "doc_id": doc_id,
                    "filename": rec.get("filename", "document"),
                    "chunk_index": idx,
                    "text": piece,
                }
            )
        rec_vecs = rec.get("chunk_vectors")
        if isinstance(rec_vecs, list) and len(rec_vecs) == len(texts):
            serverless_vecs.extend(rec_vecs)
        else:
            all_have_vectors = False

    index: Any = None
    if chunks and _vector_stack_available():
        import faiss

        embedder = _get_embedder()
        vecs = _encode_texts(embedder, [c["text"] for c in chunks])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
    elif chunks and all_have_vectors and len(serverless_vecs) == len(chunks):
        index = serverless_vecs
    elif chunks and _get_hf_token():
        hf_vecs = _hf_embed_texts([c["text"] for c in chunks])
        if hf_vecs and len(hf_vecs) == len(chunks):
            index = hf_vecs

    _persist_user_store(user_id, docs, chunks, index)
    return docs, chunks, index


def _load_user_store(user_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    safe_id = _safe_user_id(user_id)
    udir = _user_dir(user_id)
    udir_str = str(udir)
    cached = _USER_CACHE.get(user_id)
    if cached is not None and cached[0] == udir_str:
        return cached[1], cached[2], cached[3]

    docs_path = udir / "docs.json"
    chunks_path = udir / "chunks.json"
    index_path = udir / "index.faiss"
    vectors_path = udir / "vectors.json"

    if not docs_path.is_file():
        docs, chunks, index = _hydrate_store_from_db(user_id, safe_id)
        if docs or chunks:
            return docs, chunks, index

    docs = json.loads(docs_path.read_text(encoding="utf-8")) if docs_path.is_file() else []
    chunks = json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.is_file() else []
    index: Any = None
    if index_path.is_file() and chunks and _vector_stack_available():
        import faiss

        index = faiss.read_index(str(index_path))
    elif vectors_path.is_file() and chunks:
        loaded_vecs = json.loads(vectors_path.read_text(encoding="utf-8"))
        if isinstance(loaded_vecs, list) and len(loaded_vecs) == len(chunks):
            index = loaded_vecs

    _USER_CACHE[user_id] = (udir_str, docs, chunks, index)
    return docs, chunks, index


def _persist_user_store(
    user_id: str,
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    index: Any,
) -> None:
    udir = _user_dir(user_id)
    udir_str = str(udir)
    (udir / "docs.json").write_text(json.dumps(docs), encoding="utf-8")
    (udir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    index_path = udir / "index.faiss"
    vectors_path = udir / "vectors.json"

    if not chunks or index is None:
        if index_path.is_file():
            index_path.unlink()
        if vectors_path.is_file():
            vectors_path.unlink()
        _USER_CACHE[user_id] = (udir_str, docs, chunks, None)
    elif isinstance(index, list):
        if index_path.is_file():
            index_path.unlink()
        vectors_path.write_text(json.dumps(index), encoding="utf-8")
        _USER_CACHE[user_id] = (udir_str, docs, chunks, index)
    elif _vector_stack_available():
        import faiss

        if vectors_path.is_file():
            vectors_path.unlink()
        faiss.write_index(index, str(index_path))
        _USER_CACHE[user_id] = (udir_str, docs, chunks, index)
    else:
        _USER_CACHE[user_id] = (udir_str, docs, chunks, None)


def index_user_documents(user_id: str, files: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
    """Extract, chunk, persist to Firestore, and embed via local BGE+FAISS or HF Router BGE."""
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]], list[str]]] = []
    all_new_texts: list[str] = []

    for filename, raw_bytes in files:
        text = extract_text_from_bytes(filename, raw_bytes)
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError(f"Could not extract readable text from '{filename}'.")

        doc_id = uuid.uuid4().hex[:12]
        safe_name = Path(filename).name[:120]
        doc_meta = {
            "id": doc_id,
            "filename": safe_name,
            "chunks": len(pieces),
            "uploaded_at": time.time(),
        }
        chunk_dicts = [
            {
                "doc_id": doc_id,
                "filename": safe_name,
                "chunk_index": idx,
                "text": piece,
            }
            for idx, piece in enumerate(pieces)
        ]
        prepared.append((doc_meta, chunk_dicts, pieces))
        all_new_texts.extend(pieces)

    if not all_new_texts:
        return []

    use_vectors = _vector_stack_available()
    new_vectors = None
    hf_vectors = None
    if use_vectors:
        embedder = _get_embedder()
        new_vectors = _encode_texts(embedder, all_new_texts)
    elif _get_hf_token():
        hf_vectors = _hf_embed_texts(all_new_texts)

    with _RAG_LOCK:
        docs, chunks, index = _load_user_store(user_id)
        docs = list(docs)
        chunks = list(chunks)
        vectors_by_doc: dict[str, list[list[float]]] = {}

        if use_vectors and new_vectors is not None:
            import faiss

            if index is None or isinstance(index, list):
                index = faiss.IndexFlatIP(new_vectors.shape[1])
            index.add(new_vectors)
        elif hf_vectors is not None:
            offset = 0
            for doc_meta, chunk_dicts, _ in prepared:
                cnt = len(chunk_dicts)
                vectors_by_doc[doc_meta["id"]] = hf_vectors[offset : offset + cnt]
                offset += cnt
            if isinstance(index, list) and len(index) == len(chunks):
                index = list(index) + hf_vectors
            elif not chunks:
                index = list(hf_vectors)
            else:
                index = None

        uploaded_metas: list[dict[str, Any]] = []
        safe_id = _safe_user_id(user_id)
        for doc_meta, chunk_dicts, _ in prepared:
            docs.append(doc_meta)
            chunks.extend(chunk_dicts)
            uploaded_metas.append(doc_meta)

        _sync_rag_docs_batch(safe_id, prepared, vectors_by_doc=vectors_by_doc)
        _persist_user_store(user_id, docs, chunks, index)
    return uploaded_metas


def index_user_document(user_id: str, filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Single-file convenience wrapper using incremental batch indexing."""
    return index_user_documents(user_id, [(filename, raw_bytes)])[0]


def list_user_documents(user_id: str) -> list[dict[str, Any]]:
    if not user_id:
        return []
    with _RAG_LOCK:
        docs, _, _ = _load_user_store(user_id)
        return list(docs)


def delete_user_document(user_id: str, doc_id: str) -> bool:
    """Remove a document and rebuild FAISS or serverless float vectors without re-embedding."""
    with _RAG_LOCK:
        docs, chunks, index = _load_user_store(user_id)
        new_docs = [d for d in docs if d["id"] != doc_id]
        if len(new_docs) == len(docs):
            return False

        keep_indices = [i for i, c in enumerate(chunks) if c["doc_id"] != doc_id]
        new_chunks = [chunks[i] for i in keep_indices]

        new_index: Any = None
        if new_chunks and _vector_stack_available():
            import faiss
            import numpy as np

            if index is not None and not isinstance(index, list) and index.ntotal == len(chunks):
                all_vecs = index.reconstruct_n(0, index.ntotal)
                kept_vecs = np.asarray(all_vecs[keep_indices], dtype="float32")
                new_index = faiss.IndexFlatIP(kept_vecs.shape[1])
                new_index.add(kept_vecs)
            else:
                embedder = _get_embedder()
                vecs = _encode_texts(embedder, [c["text"] for c in new_chunks])
                new_index = faiss.IndexFlatIP(vecs.shape[1])
                new_index.add(vecs)
        elif new_chunks and isinstance(index, list) and len(index) == len(chunks):
            new_index = [index[i] for i in keep_indices]

        _persist_user_store(user_id, new_docs, new_chunks, new_index)
        _delete_rag_doc_from_db(_safe_user_id(user_id), doc_id)
        return True


def _lexical_rank_chunks(chunks: list[dict[str, Any]], query: str, top_k: int) -> list[dict[str, Any]]:
    """Pure-Python IDF-weighted lexical retrieval fallback for lightweight serverless environments."""
    import math
    import re

    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]{2,}", text.lower())

    q_terms = set(_tokens(query))
    if not chunks:
        return []
    k = min(max(1, top_k), len(chunks))
    if not q_terms:
        return [{**c, "score": 0.0} for c in chunks[:k]]

    doc_tokens = [_tokens(c.get("text", "") + " " + c.get("filename", "")) for c in chunks]
    n_docs = len(chunks)
    df = {t: sum(1 for toks in doc_tokens if t in toks) for t in q_terms}

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk, toks in zip(chunks, doc_tokens):
        if not toks:
            scored.append((0.0, chunk))
            continue
        tf = {}
        for tok in toks:
            if tok in q_terms:
                tf[tok] = tf.get(tok, 0) + 1
        score = 0.0
        norm_len = max(1.0, math.sqrt(len(toks)))
        for term, cnt in tf.items():
            idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
            score += (cnt / norm_len) * idf
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [{**chunk, "score": float(score)} for score, chunk in scored[:k]]


def _is_overview_query(query: str) -> bool:
    low = (query or "").lower()
    markers = (
        "summar", "overview", "about this", "about it", "tell me about", "what is this",
        "what is it", "what's it", "whats it", "whats in", "what's in", "what is in",
        "function", "functiolat", "requirement", "explain", "describe", "detail",
    )
    return any(m in low for m in markers)


def _blend_overview_chunks(
    ranked: list[dict[str, Any]],
    candidate_chunks: list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """For summary/broad queries, preserve top ranked matches while adding leading overview chunks."""
    if not candidate_chunks:
        return []
    k = min(max(1, top_k), len(candidate_chunks))
    if not _is_overview_query(query):
        return ranked[:k]

    seen: set[tuple[str, int]] = set()
    blended: list[dict[str, Any]] = []
    # Keep top ranked match(es) first so score ordering remains faithful
    for ch in ranked[:max(1, k - 2)]:
        key = (ch.get("doc_id", ""), int(ch.get("chunk_index", 0)))
        if key not in seen:
            seen.add(key)
            blended.append(ch)
    # Also include first 2 leading chunks so document title/purpose/intro are visible
    for ch in candidate_chunks[:2]:
        if len(blended) >= k:
            break
        key = (ch.get("doc_id", ""), int(ch.get("chunk_index", 0)))
        if key not in seen:
            seen.add(key)
            blended.append({**ch, "score": float(ch.get("score", 0.5))})
    for ch in ranked:
        if len(blended) >= k:
            break
        key = (ch.get("doc_id", ""), int(ch.get("chunk_index", 0)))
        if key not in seen:
            seen.add(key)
            blended.append(ch)
    return blended[:k]


def retrieve_user_chunks(
    user_id: str,
    query: str,
    top_k: int = 5,
    filenames: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Run BAAI/bge-small-en-v1.5 search (local FAISS, or HF Router cosine on Vercel) scoped to attached files when specified."""
    with _RAG_LOCK:
        docs, chunks, index = _load_user_store(user_id)
        if not chunks:
            return []

        allowed_indices = list(range(len(chunks)))
        if filenames:
            wanted = {Path(f).name for f in filenames if f}
            filtered = [i for i, c in enumerate(chunks) if c.get("filename") in wanted]
            if filtered:
                allowed_indices = filtered

        candidate_chunks = [chunks[i] for i in allowed_indices]
        allowed_set = set(allowed_indices)
        k = min(max(1, top_k), len(candidate_chunks))

        if index is not None and not isinstance(index, list) and _vector_stack_available():
            embedder = _get_embedder()
            q_vec = _encode_texts(embedder, [_BGE_QUERY_PREFIX + query.strip()])
            search_k = min(len(chunks), max(k * 4, 20)) if filenames else k
            scores, indices = index.search(q_vec, search_k)

            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(chunks) and idx in allowed_set:
                    item = dict(chunks[idx])
                    item["score"] = float(score)
                    results.append(item)
            if len(results) < k:
                seen_ids = {(r["doc_id"], r["chunk_index"]) for r in results}
                for ch in candidate_chunks:
                    if len(results) >= k:
                        break
                    if (ch["doc_id"], ch["chunk_index"]) not in seen_ids:
                        results.append({**ch, "score": 0.0})
            return _blend_overview_chunks(results, candidate_chunks, query, top_k=k)

        if _get_hf_token():
            full_vecs = index if (isinstance(index, list) and len(index) == len(chunks)) else None
            if full_vecs is not None:
                cand_vecs = [full_vecs[i] for i in allowed_indices]
            else:
                cand_vecs = _hf_embed_texts([c["text"] for c in candidate_chunks])
                if cand_vecs and len(cand_vecs) == len(chunks):
                    _persist_user_store(user_id, docs, chunks, cand_vecs)

            q_vecs = _hf_embed_texts([_BGE_QUERY_PREFIX + query.strip()]) if cand_vecs else None
            if cand_vecs and q_vecs and len(cand_vecs) == len(candidate_chunks):
                qv = q_vecs[0]
                scored = [
                    (sum(a * b for a, b in zip(qv, cand_vecs[j])), candidate_chunks[j])
                    for j in range(len(candidate_chunks))
                ]
                scored.sort(key=lambda pair: pair[0], reverse=True)
                ranked = [{**chunk, "score": float(score)} for score, chunk in scored[:k]]
                return _blend_overview_chunks(ranked, candidate_chunks, query, top_k=k)

        ranked_lex = _lexical_rank_chunks(candidate_chunks, query, top_k=k)
        return _blend_overview_chunks(ranked_lex, candidate_chunks, query, top_k=k)
