"""Download published FAFB v783 CSVs from public static archive.

If direct access fails, download these files through the Codex official portal.
Verify licensing and version consistency before using them.
"""
import argparse
from pathlib import Path
from urllib.request import urlopen

BASE='https://storage.googleapis.com/flywire-data/codex/data/fafb/783/'
FILES=['consolidated_cell_types.csv.gz','classification.csv.gz','connections.csv.gz']

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='data/flywire',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        path=a.out/name
        if path.exists():
            print('Existing file; skipping',path);continue
        try:
            with urlopen(BASE+name,timeout=45) as inp, open(path.with_suffix(path.suffix+'.part'),'wb') as out:
                while True:
                    block=inp.read(2*1024*1024)
                    if not block: break
                    out.write(block)
            path.with_suffix(path.suffix+'.part').rename(path)
            print('Downloaded',path)
        except Exception as exc:
            print('Download failed:',name,exc)
            print('Manual download portal: https://codex.flywire.ai/api/download?dataset=fafb')
            raise SystemExit(1)

if __name__ == '__main__':main()
