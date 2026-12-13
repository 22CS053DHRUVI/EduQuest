"""Catalog metadata and strict retrieval scope selection."""
from pathlib import PurePosixPath
import re

CHAPTER = 'Chapter'
SUBJECT = 'Subject'
CLASS = 'Class'
UPLOAD = 'My PDF'

# Verified against the recovered Class XII PDFs (2024-25 edition).
# These are path-specific aliases, not guesses from arbitrary NCERT file codes.
ALIASES = {
    '12th/Physics/Part-II/leph201.pdf': 'Ray Optics and Optical Instruments',
    '12th/Physics/Part-II/leph202.pdf': 'Wave Optics',
    '12th/Physics/Part-II/leph203.pdf': 'Dual Nature of Radiation and Matter',
    '12th/Physics/Part-II/leph204.pdf': 'Atoms',
    '12th/Physics/Part-II/leph205.pdf': 'Nuclei',
    '12th/Physics/Part-II/leph206.pdf': 'Semiconductor Electronics: Materials, Devices and Simple Circuits',
    '12th/Physics/Part-I/Electromagnettic Induction.pdf': 'Electromagnetic Induction',
}

SUPPLEMENTS = {
    '12th/Biology/INTRO.pdf': 'Introductory pages',
    '12th/Chemistry/Part-I/lech1a1.pdf': 'Appendix: atomic and molar masses',
    '12th/Chemistry/Part-I/lech1an.pdf': 'Answer key',
    '12th/Chemistry/Part-I/lech1ps.pdf': 'Preliminary pages',
    '12th/Chemistry/Part-II/lech2an.pdf': 'Answer key',
    '12th/Chemistry/Part-II/lech2ps.pdf': 'Preliminary pages',
    '12th/Physics/Part-I/leph1an.pdf': 'Answer key',
    '12th/Physics/Part-I/leph1ps.pdf': 'Preliminary pages',
    '12th/Physics/Part-II/leph2ps.pdf': 'Preliminary pages',
}


def document_metadata(key):
    parts = PurePosixPath(key).parts
    if len(parts) < 3:
        raise ValueError('Expected a class/subject/document catalog key')
    grade, subject = parts[:2]
    fallback = re.sub(r'\s+', ' ', PurePosixPath(key).stem.replace('_', ' ')).strip()
    if fallback.isupper():
        fallback = fallback.title()
    title = ALIASES.get(key, SUPPLEMENTS.get(key, fallback))
    return {'class': grade, 'subject': subject, 'chapter': title,
            'document': key, 'kind': 'supplement' if key in SUPPLEMENTS else 'chapter'}


def document_choices(docs, grade, subject):
    choices = []
    for key in sorted(docs):
        meta = document_metadata(key)
        if (meta['class'], meta['subject']) != (grade, subject):
            continue
        part = ' / '.join(PurePosixPath(key).parts[2:-1])
        label = meta['chapter'] + (f' — {part}' if part else '')
        if meta['kind'] == 'supplement':
            label += ' (supplement)'
        choices.append((label, key))
    return sorted(choices, key=lambda pair: (pair[1] in SUPPLEMENTS, pair[0].casefold(), pair[1]))


def select_documents(docs, scope, grade, subject=None, chapter=None):
    if scope not in {CHAPTER, SUBJECT, CLASS}:
        raise ValueError('Unknown library search scope')
    if not grade:
        raise ValueError('Select a class')
    if scope != CLASS and not subject:
        raise ValueError('Select a subject')
    if scope == CHAPTER and not chapter:
        raise ValueError('Select a chapter')
    selected = {}
    for key, path in sorted(docs.items()):
        meta = document_metadata(key)
        if meta['class'] != grade:
            continue
        if scope != CLASS and meta['subject'] != subject:
            continue
        if scope == CHAPTER:
            if key != chapter:
                continue
        elif meta['kind'] == 'supplement':
            continue
        selected[key] = path
    if not selected:
        raise ValueError('No eligible PDFs in this scope. Add textbooks or change your selection.')
    return selected
