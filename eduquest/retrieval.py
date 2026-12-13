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

class Retriever:
    def __init__(self, settings):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.faiss, self.cfg = faiss, settings
        self.embedder = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        self.lock = threading.RLock()
        if settings.chunk_size > self.embedder.max_seq_length:
            raise ValueError('CHUNK_SIZE exceeds embedding model token limit')

    def encode(self, texts):
        return np.ascontiguousarray(self.embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def index(self, path, persist=True):
        cfg = self.cfg
        key = hashlib.sha256(json.dumps([document_hash(path), cfg.embedding_model, cfg.chunk_size, cfg.overlap, 1]).encode()).hexdigest()
        base = cfg.index_dir / key
        idx_path, meta_path = base.with_suffix('.faiss'), base.with_suffix('.json')
        with self.lock:
            if persist and idx_path.exists() and meta_path.exists():
                try:
                    idx = self.faiss.read_index(str(idx_path))
                    chunks = json.loads(meta_path.read_text(encoding='utf-8'))
                    if idx.ntotal == len(chunks) and idx.d == self.embedder.get_sentence_embedding_dimension():
                        return idx, chunks
                except (ValueError, RuntimeError, OSError):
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

    def search(self, path, question, persist=True):
        with self.lock:
            idx, chunks = self.index(path, persist)
            scores, ids = idx.search(self.encode([question]), min(self.cfg.top_k, idx.ntotal))
            return valid_hits(scores[0], ids[0], chunks, self.cfg.min_similarity)
