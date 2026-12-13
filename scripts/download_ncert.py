"""Download a user-selected official NCERT PDF for personal reference."""
import argparse
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import tempfile
from eduquest.config import Settings

def official(url):
    u=urlsplit(url)
    return u.scheme=='https' and u.hostname in {'ncert.nic.in','www.ncert.nic.in'} and u.path.lower().endswith('.pdf')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('url'); p.add_argument('--class',dest='grade',choices=['11th','12th'],required=True)
    p.add_argument('--subject',choices=['Physics','Chemistry','Biology','Mathematics'],required=True)
    p.add_argument('--name',required=True,help='Output PDF filename (e.g. chapter-01.pdf)')
    a=p.parse_args()
    if not official(a.url) or Path(a.name).name!=a.name or not a.name.lower().endswith('.pdf'):
        p.error('Use an official HTTPS NCERT PDF URL and a plain .pdf filename')
    dest=Settings().data_dir/a.grade/a.subject/a.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise SystemExit('Already exists: '+str(dest))
    with urlopen(Request(a.url,headers={'User-Agent':'EduQuest-local-reference/2.0'}),timeout=60) as r:
        if not official(r.geturl()): raise ValueError('Unexpected redirect')
        data=r.read(25*1024*1024+1)
    if not data.startswith(b'%PDF-') or len(data)>25*1024*1024: raise ValueError('Invalid or oversized PDF')
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        f.write(data); temp=Path(f.name)
    temp.replace(dest); print(dest)
if __name__=='__main__': main()
