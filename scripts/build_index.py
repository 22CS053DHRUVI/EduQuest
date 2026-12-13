from eduquest.config import Settings
from eduquest.documents import catalog
from eduquest.retrieval import Retriever

def main():
    cfg=Settings().validate(); docs=catalog(cfg.data_dir)
    if not docs:
        raise SystemExit('No PDF files. See data/README.md.')
    retriever=Retriever(cfg)
    for name,path in docs.items():
        idx,_=retriever.index(path)
        print(f'{name}: {idx.ntotal} chunks')

if __name__=='__main__': main()
