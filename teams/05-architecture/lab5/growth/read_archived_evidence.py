"""Verify or restore compacted historical evidence; never trains or changes source files."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--restore-to',type=Path);p.add_argument('--bundle',choices=['history','dependencies'],default='history');a=p.parse_args()
 name='dependency-qualification.json' if a.bundle=='dependencies' else 'archived-records.json'
 bundle=json.loads((ROOT/'evidence'/name).read_text(encoding='utf8'))
 assert bundle['schema']=='g5-historical-evidence/1'
 for name,record in bundle['files'].items():
  path=Path(name);assert not path.is_absolute()and'..'not in path.parts
  raw=record['utf8_text'].encode('utf8');assert len(raw)==record['bytes']and hashlib.sha256(raw).hexdigest()==record['sha256'],name
 if a.restore_to:
  assert not a.restore_to.exists(),'Restore to a new directory; existing files are never overwritten'
  a.restore_to.mkdir(parents=True)
  for name,record in bundle['files'].items():
   path=a.restore_to/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(record['utf8_text'].encode('utf8'))
 print('PASS:',len(bundle['files']),'historical files verified'+('; restored under '+str(a.restore_to)if a.restore_to else ''))
if __name__=='__main__':main()
