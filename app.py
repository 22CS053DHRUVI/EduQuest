from pathlib import Path
import html
import logging
import threading
import gradio as gr
from eduquest.config import Settings
from eduquest.documents import catalog
from eduquest.retrieval import Retriever
from eduquest.llm import make_provider
from eduquest.pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
cfg = Settings().validate()
engine = None
init_lock = threading.Lock()

def pipeline():
    global engine
    with init_lock:
        if engine is None:
            engine = Pipeline(cfg, Retriever(cfg), make_provider(cfg))
    return engine

def classes():
    return sorted({k.split('/')[0] for k in catalog(cfg.data_dir)})

def subjects(c):
    return sorted({k.split('/')[1] for k in catalog(cfg.data_dir) if k.split('/')[0] == c})

def books(c,s):
    return [k for k in catalog(cfg.data_dir) if k.split('/')[:2] == [c,s]]

def on_class(c):
    s = subjects(c); b = books(c,s[0]) if s else []
    return gr.update(choices=s,value=s[0] if s else None),gr.update(choices=b,value=b[0] if b else None)

def on_subject(c,s):
    b=books(c,s)
    return gr.update(choices=b,value=b[0] if b else None)

def ask(source, book, upload, question, mode):
    try:
        if source == 'My PDF':
            if not cfg.uploads or cfg.mode == 'demo':
                raise ValueError('Private uploads are disabled in public demo mode')
            if cfg.provider == 'openai_compatible' and not cfg.remote_documents:
                raise ValueError('Remote document processing requires explicit administrator opt-in')
            if not upload:
                raise ValueError('Upload a PDF first')
            path, persist = Path(upload), False
        else:
            path, persist = catalog(cfg.data_dir).get(book), True
            if path is None:
                raise ValueError('Add textbooks to data/ncert and restart, or choose My PDF')
        answer, hits, timings = pipeline().answer(path, question, mode, persist)
        evidence = '\n\n'.join(f'**{x["id"]} · PDF page {x["page"]} · similarity {x["score"]:.3f}**\n\n'+html.escape(x['text']) for x in hits)
        stats = f'Retrieval: {timings["retrieval"]:.2f}s | Generation: {timings["generation"]:.2f}s'
        return answer, evidence or 'No sources retrieved.', stats
    except Exception as exc:
        logging.exception('Request failed')
        return (f'Unable to answer: {html.escape(str(exc))}' if cfg.mode=='local' else 'Unable to answer. Check your selection or try again later.'), '', ''

with gr.Blocks(title='EduQuest 2.0', theme=gr.themes.Soft()) as app:
    gr.Markdown('# 📘 EduQuest\nLearn smarter. Understand deeper.\n\nTextbook-grounded Q&A · MPNet · FAISS · Configurable LLM')
    source = gr.Radio(['Library']+(['My PDF'] if cfg.mode=='local' and cfg.uploads else []),value='Library',label='Source')
    cs=classes(); ss=subjects(cs[0]) if cs else []; bs=books(cs[0],ss[0]) if ss else []
    with gr.Row():
        c=gr.Dropdown(cs,value=cs[0] if cs else None,label='Class')
        s=gr.Dropdown(ss,value=ss[0] if ss else None,label='Subject')
        b=gr.Dropdown(bs,value=bs[0] if bs else None,label='Chapter / book')
    upload=gr.File(file_types=['.pdf'],type='filepath',label='Your private PDF (25 MB max)',visible=False)
    source.change(lambda v: gr.update(visible=v=='My PDF'),source,upload,api_name=False)
    c.change(on_class,c,[s,b],api_name=False)
    s.change(on_subject,[c,s],b,api_name=False)
    question=gr.Textbox(label='Ask EduQuest',lines=3)
    mode=gr.Radio(['Explain','Short answer','Key points'],value='Explain',label='Answer style')
    submit=gr.Button('Ask EduQuest',variant='primary')
    answer=gr.Markdown(); timing=gr.Markdown()
    with gr.Accordion('Source Explorer — retrieved evidence',open=False):
        evidence=gr.Markdown()
    submit.click(ask,[source,b,upload,question,mode],[answer,evidence,timing],concurrency_limit=1,api_name=False)
    gr.Markdown('Page numbers refer to PDF pages. Similarity is not answer confidence. Verify answers against the source.')

if __name__=='__main__':
    app.queue(max_size=8).launch(server_name=cfg.host,server_port=cfg.port,share=False,max_file_size='25mb',show_error=False)
