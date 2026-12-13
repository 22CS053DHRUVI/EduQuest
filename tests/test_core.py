from types import SimpleNamespace
import numpy as np
from eduquest.retrieval import valid_hits
from eduquest.pipeline import Pipeline, build_prompt
from eduquest.documents import catalog, pdf_pages
import pymupdf as fitz

def test_invalid_ids():
    assert len(valid_hits([.9,.8,.7,float('nan')],[0,-1,99,0],[{'page':1,'text':'x'}],.2))==1

def test_pdf_catalog(tmp_path):
    p=tmp_path/'12th'/'Physics'/'chapter.pdf'; p.parent.mkdir(parents=True)
    with fitz.open() as d:
        page=d.new_page(); page.insert_text((50,50),'A fictional test textbook.'); d.save(p)
    assert list(catalog(tmp_path))==['12th/Physics/chapter.pdf']
    assert list(pdf_pages(p))[0][0]==1

def test_budget():
    p,h=build_prompt('q',[{'page':1,'text':'x'*200},{'page':2,'text':'short'}],'Explain',80)
    assert h[0]['page']==2 and '[S1]' in p

def test_abstention():
    r=SimpleNamespace(search=lambda *a: [])
    p=SimpleNamespace(generate=lambda *a: (_ for _ in ()).throw(AssertionError('must not generate')))
    cfg=SimpleNamespace(context_window=4096,max_new_tokens=400)
    assert not Pipeline(cfg,r,p).answer('path','question')[1]

def test_invalid_citations():
    r=SimpleNamespace(search=lambda *a:[{'page':1,'text':'test evidence','score':.8}])
    p=SimpleNamespace(generate=lambda *a:'Answer [S1] [S9]')
    cfg=SimpleNamespace(context_window=4096,max_new_tokens=400)
    answer,sources,_=Pipeline(cfg,r,p).answer('path','question')
    assert '[S1]' in answer and '[S9]' not in answer and sources[0]['page']==1
