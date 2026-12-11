"""Seal a release only after development checks; never overwrite an existing seal."""
from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent
target=base/'source_manifest.json'
if target.exists(): raise SystemExit('Already sealed; create another protocol version instead')
target.write_text(json.dumps({p.relative_to(base/'source').as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((base/'source').rglob('*')) if p.is_file() and p.suffix in ('.py','.json')},indent=2),encoding='utf-8')
