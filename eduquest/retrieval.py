from collections import OrderedDict
import hashlib
import json
import threading
import tempfile
from pathlib import Path
import numpy as np

def valid_hits(scores, ids, chunks, threshold):
    return [{**chunks[int(i)], 'score': float(s)} for s, i in zip(scores, ids)
            if 0 <= int(i) < len(chunks) and np.isfinite(s) and s >= threshold]

from .documents import document_hash, split_pages
from .library import document_metadata

class Retriever:
    def __init__(self, settings):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.faiss, self.cfg = faiss, settings
        self.embedder = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        self.lock = threading.RLock()
        # Bounded in-process cache; private uploads never enter it.
        self.memory_cache = OrderedDict()
        self.memory_cache_size = 64
        if settings.chunk_size > self.embedder.max_seq_length:
            raise ValueError('CHUNK_SIZE exceeds embedding model token limit')

    def encode(self, texts):
        return np.ascontiguousarray(self.embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def index(self, path, persist=True):
        if not persist:
            with self.lock:
                return self._load_or_build(path, False)
        path = Path(path).resolve()
        stat = path.stat()
        signature = (path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        with self.lock:
            if signature in self.memory_cache:
                self.memory_cache.move_to_end(signature)
                return self.memory_cache[signature]
            result = self._load_or_build(path, True)
            # Remove stale entries for this path and bound resident memory.
            for old in list(self.memory_cache):
                if old[0] == path:
                    del self.memory_cache[old]
            self.memory_cache[signature] = result
            while len(self.memory_cache) > self.memory_cache_size:
                self.memory_cache.popitem(last=False)
            return result

    def _load_or_build(self, path, persist=True):
        cfg = self.cfg
        key = hashlib.sha256(json.dumps([document_hash(path), cfg.embedding_model, cfg.chunk_size, cfg.overlap, 1]).encode()).hexdigest()
        base = cfg.index_dir / key
        idx_path, meta_path = base.with_suffix('.faiss'), base.with_suffix('.json')
        with self.lock:
            if persist and idx_path.exists() and meta_path.exists():
                try:
                    idx = self.faiss.read_index(str(idx_path))
                    chunks = json.loads(meta_path.read_text(encoding='utf-8'))
                    dimension = getattr(self.embedder, 'get_embedding_dimension', None)
                    if dimension is None:
                        dimension = self.embedder.get_sentence_embedding_dimension
                    if idx.ntotal == len(chunks) and idx.d == dimension():
                        return idx, chunks
                except (ValueError, RuntimeError, OSError, TypeError):
                    pass
            chunks = split_pages(path, self.embedder.tokenizer, cfg.chunk_size, cfg.overlap)
            vectors = self.encode([c['text'] for c in chunks])
            idx = self.faiss.IndexFlatIP(vectors.shape[1])
            idx.add(vectors)
            if persist:
                cfg.index_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=cfg.index_dir) as tmp:
                    a, b = Path(tmp)/'index', Path(tmp)/'meta'
                    self.faiss.write_index(idx, str(a))
                    b.write_text(json.dumps(chunks, ensure_ascii=False), encoding='utf-8')
                    a.replace(idx_path); b.replace(meta_path)
            return idx, chunks

    def _search_index(self, idx, chunks, query):
        if not idx.ntotal:
            return []
        scores, ids = idx.search(query, min(self.cfg.top_k, idx.ntotal))
        hits = valid_hits(scores[0], ids[0], chunks, self.cfg.min_similarity)
        # Keep source-local chunk position for diagnostics and citations.
        valid_ids = [int(i) for s, i in zip(scores[0], ids[0])
                     if 0 <= int(i) < len(chunks) and np.isfinite(s)
                     and s >= self.cfg.min_similarity]
        return [{**hit, 'chunk_index': i} for hit, i in zip(hits, valid_ids)]

    def search(self, path, question, persist=True):
        with self.lock:
            idx, chunks = self.index(path, persist)
            query = self.encode([question])
            return [{**hit, 'document': Path(path).name, 'chapter': Path(path).stem}
                    for hit in self._search_index(idx, chunks, query)]

    def search_many(self, documents, question):
        """Exact global top-k across eligible per-document IndexFlatIP indexes."""
        if not documents:
            return []
        with self.lock:
            query = self.encode([question])
            candidates = []
            for key, path in sorted(documents.items()):
                idx, chunks = self.index(path, persist=True)
                meta = document_metadata(key)
                candidates.extend({**hit, **meta, 'chunk_id': f"{key}#{hit['chunk_index']}"}
                                  for hit in self._search_index(idx, chunks, query))
            # Scores are comparable: all indexes use the same normalized model.
            candidates.sort(key=lambda h: (-h['score'], h['document'], h['chunk_index']))
            return candidates[:self.cfg.top_k]
