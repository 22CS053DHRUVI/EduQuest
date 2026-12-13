from pathlib import Path
import hashlib
import re
import pymupdf as fitz

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 350

def catalog(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): p for p in sorted(root.glob('*/*/**/*.pdf'))
            if p.is_file() and p.resolve().is_relative_to(root.resolve())}

def pdf_pages(path):
    path = Path(path)
    if path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError('PDF exceeds the 25 MB limit')
    with fitz.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError('A readable, unencrypted PDF is required')
        if len(doc) > MAX_PAGES:
            raise ValueError('PDF exceeds the 350 page limit; split it by chapter')
        for i, page in enumerate(doc):
            text = re.sub(r'\s+', ' ', page.get_text('text')).strip()
            if text:
                yield i+1, text

def document_hash(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def split_pages(path, tokenizer, size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for page, text in pdf_pages(path):
        for part in splitter.split_text(text):
            chunks.append({'page': page, 'text': part})
    if not chunks:
        raise ValueError('No extractable text; scanned PDFs require OCR (not included)')
    return chunks
