from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from threading import RLock
import numpy as np
import pytest

from eduquest.library import CHAPTER, SUBJECT, CLASS, document_choices, document_metadata, select_documents
from eduquest.retrieval import Retriever
from eduquest.pipeline import Pipeline

OPTICS = '12th/Physics/Part-II/leph201.pdf'
CURRENT = '12th/Physics/Part-I/Current Electricity.pdf'
BIO = '12th/Biology/ECOSYSTEM.pdf'
ANSWERS = '12th/Physics/Part-I/leph1an.pdf'
OTHER = '11th/Physics/Motion.pdf'
DOCS = {key: Path(key) for key in [OPTICS, CURRENT, BIO, ANSWERS, OTHER]}


def test_subject_scope_excludes_other_subjects_classes_and_supplements():
    assert set(select_documents(DOCS, SUBJECT, '12th', 'Physics')) == {OPTICS, CURRENT}


def test_class_scope_ignores_stale_subject_and_chapter():
    assert set(select_documents(DOCS, CLASS, '12th', 'Invalid', OTHER)) == {OPTICS, CURRENT, BIO}


def test_chapter_scope_rejects_mismatched_selection_and_allows_explicit_supplement():
    with pytest.raises(ValueError, match='No eligible PDFs'):
        select_documents(DOCS, CHAPTER, '12th', 'Biology', OPTICS)
    assert list(select_documents(DOCS, CHAPTER, '12th', 'Physics', ANSWERS)) == [ANSWERS]


def test_readable_chapter_labels_preserve_catalog_keys():
    choices = dict(document_choices(DOCS, '12th', 'Physics'))
    assert choices['Ray Optics and Optical Instruments — Part-II'] == OPTICS
    assert document_metadata(OPTICS)['chapter'] == 'Ray Optics and Optical Instruments'


class FakeIndex:
    def __init__(self, scores):
        self.scores = scores
        self.ntotal = len(scores)

    def search(self, query, k):
        assert query.shape == (1, 2)
        return np.array([self.scores[:k]]), np.array([list(range(k))])


def test_global_top_k_and_one_query_embedding():
    r = Retriever.__new__(Retriever)
    r.lock = RLock()
    r.cfg = SimpleNamespace(top_k=2, min_similarity=0.25)
    calls = []
    def encode(texts):
        calls.append(texts)
        return np.array([[1., 0.]], dtype=np.float32)
    r.encode = encode
    def index(path, persist):
        assert persist
        scores = [.95, .30] if path == DOCS[OPTICS] else [.70, .10]
        return FakeIndex(scores), [{'page':1,'text':'first'}, {'page':2,'text':'second'}]
    r.index = index
    hits = r.search_many(select_documents(DOCS, SUBJECT, '12th', 'Physics'), 'convex lens')
    assert calls == [['convex lens']]
    assert [h['document'] for h in hits] == [OPTICS, CURRENT]
    assert hits[0]['chapter'] == 'Ray Optics and Optical Instruments'
    assert hits[0]['chunk_id'] == OPTICS + '#0'


def test_global_threshold_can_return_no_results():
    r = Retriever.__new__(Retriever)
    r.lock = RLock()
    r.cfg = SimpleNamespace(top_k=5, min_similarity=.25)
    r.encode = lambda texts: np.array([[1., 0.]], dtype=np.float32)
    r.index = lambda path, persist: (FakeIndex([.1]), [{'page':1,'text':'irrelevant'}])
    assert r.search_many({OPTICS:DOCS[OPTICS]}, 'unrelated') == []


def test_pipeline_multi_document_prompt_keeps_distinct_citations():
    seen = []
    hits = [
        {'page':3,'text':'lens formula','score':.9, **document_metadata(OPTICS)},
        {'page':3,'text':'current formula','score':.8, **document_metadata(CURRENT)},
    ]
    r = SimpleNamespace(search_many=lambda docs, q: hits)
    p = SimpleNamespace(generate=lambda prompt: seen.append(prompt) or 'Answer [S1] [S2]')
    cfg = SimpleNamespace(context_window=4096,max_new_tokens=512)
    answer,sources,_ = Pipeline(cfg,r,p).answer({OPTICS:DOCS[OPTICS], CURRENT:DOCS[CURRENT]}, 'question')
    assert [s['document'] for s in sources] == [OPTICS, CURRENT]
    assert '[S1]' in answer and '[S2]' in answer
    assert OPTICS in seen[0] and CURRENT in seen[0]


def test_index_cache_invalidation_and_upload_isolation(tmp_path):
    r = Retriever.__new__(Retriever)
    r.lock = RLock()
    r.memory_cache = OrderedDict()
    r.memory_cache_size = 2
    calls = []
    def load(path, persist):
        calls.append(persist)
        return object()
    r._load_or_build = load
    p = tmp_path/'chapter.pdf'
    p.write_bytes(b'initial')
    first = r.index(p)
    assert r.index(p) is first
    p.write_bytes(b'changed content')
    assert r.index(p) is not first
    private = r.index(p, persist=False)
    assert private is not r.index(p)
    assert calls == [True, True, False]
