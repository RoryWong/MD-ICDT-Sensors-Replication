"""Fail-closed provenance guard for the isolated v2 command process.

This prevents accidental mixing, not a security boundary against malicious code.
Only files actually produced by a successful guarded command enter the registry.
"""
from pathlib import Path
import hashlib, json, sys, os
from contextlib import contextmanager

BASE = Path(__file__).resolve().parent
SOURCE = BASE/'source'
RUNS = BASE/'runs'
ACTIVE = None
ARTIFACTS = {'.csv', '.npz', '.npy', '.pt', '.pth', '.json', '.pkl', '.pickle'}

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def inside(path, root):
    return path == root or root in path.parents

def require_active():
    if ACTIVE is None:
        raise RuntimeError('service_v3 must run through experiment_systems/service_v3/launch.py; direct scripts forbidden')

class Guard:
    def __init__(self, run, information_condition='full', budget_scale=1., gap_scale=1.):
        if information_condition not in ('full','no_intent'): raise ValueError('Unknown information condition')
        self.information_condition = information_condition
        if budget_scale not in (.5,1.,2.) or gap_scale not in (.5,1.,2.): raise ValueError('Unregistered sensitivity factor')
        self.scenario_variant = {'budget_scale':float(budget_scale),'gap_scale':float(gap_scale)}
        if not run or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run):
            raise ValueError('run id must be alphanumeric / underscore / hyphen')
        self.root = (RUNS/run).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.suspended = 0
        self.created = set()
        self.reads = {}
        self.protocol = json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))
        self.signature = {'protocol_id': self.protocol['protocol_id'], 'contract_sha256': digest(BASE/'protocol.json'),
                          'source_sha256': digest(BASE/'source_manifest.json'),
                          'runtime_sha256': digest(BASE/'runtime.py'), 'launcher_sha256': digest(BASE/'launch.py')}
        files = json.loads((BASE/'source_manifest.json').read_text(encoding='utf-8'))
        for rel, sha in files.items():
            if digest(SOURCE/rel) != sha:
                raise ValueError(f'Source changed since protocol freeze: {rel}; create a new protocol version')
        registry = self.root/'.artifacts.json'
        if registry.exists() and json.loads(registry.read_text(encoding='utf-8'))['signature'] != self.signature:
            raise ValueError('Run belongs to another protocol/source revision; use a new run id')
        if registry.exists() and json.loads(registry.read_text(encoding='utf-8')).get('information_condition') != information_condition:
            raise ValueError('Information condition differs; main and ablation must use separate run ids')
        if registry.exists() and json.loads(registry.read_text(encoding='utf-8')).get('scenario_variant') != self.scenario_variant:
            raise ValueError('Business scenario differs; use a separate run id')
        self.lock = self.root/'.active.lock'
        with self.lock.open('x', encoding='utf-8') as handle:
            handle.write(str(os.getpid()))

    @contextmanager
    def internal(self):
        self.suspended += 1
        try: yield
        finally: self.suspended -= 1

    def registry_for(self, path):
        rel = path.relative_to(RUNS)
        if len(rel.parts) < 2: raise ValueError('Artifact must be inside a run directory')
        root = RUNS/rel.parts[0]
        with self.internal():
            manifest = root/'.artifacts.json'
            if not manifest.exists(): raise ValueError(f'Unversioned artifact (no registry): {path}')
            data = json.loads(manifest.read_text(encoding='utf-8'))
            if data['signature'] != self.signature and data['signature'] != self.protocol.get('allowed_import_signatures', {}).get(root.name):
                raise ValueError(f'Incompatible scoring/source version: {path}')
            expected = data['files'].get(path.relative_to(root).as_posix())
            if not expected or digest(path) != expected: raise ValueError(f'Unregistered or tampered artifact: {path}')
        self.reads[str(path)] = expected
        return data['signature']

    def verify_read(self, path):
        path = Path(path).resolve()
        if not inside(path, RUNS): raise ValueError(f'v2 refuses external/legacy artifact: {path}')
        if path in self.created: return self.signature
        return self.registry_for(path)

    def audit(self, event, args):
        if self.suspended: return
        if event in ('subprocess.Popen', 'os.system'):
            raise RuntimeError('Child process bypass disabled; run separate guarded launch commands')
        if event == 'os.rename':
            src, dst = (Path(os.fsdecode(x)).resolve() for x in args[:2])
            if not inside(dst, self.root) or src not in self.created:
                raise ValueError('Only current-command generated files may be atomically published in this run')
            if dst.name == '.artifacts.json': raise ValueError('Registry is runtime-owned')
            self.created.add(dst)
            return
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] or ''
        flags = args[2] if len(args)>2 and isinstance(args[2], int) else 0
        writing = any(c in mode for c in 'wax+') or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            if path.suffix in ARTIFACTS and not inside(path, self.root):
                raise ValueError(f'Output must stay in current v2 run: {path}')
            if inside(path, SOURCE) or (inside(path, BASE.parent.parent) and not inside(path, self.root)):
                raise ValueError(f'Output must stay in current v2 run, never old/source directories: {path}')
            if inside(path, self.root):
                if path.name == '.artifacts.json': raise ValueError('Registry is runtime-owned')
                if path.exists() and path not in self.created and path.suffix in ARTIFACTS:
                    self.verify_read(path)
                self.created.add(path)
        elif path.suffix in {'.py', '.pyc'} and inside(path, BASE.parent.parent) and not inside(path, BASE):
            raise ValueError(f'Legacy project code import forbidden: {path}')
        elif path.suffix in ARTIFACTS:
            # Python/package configuration is not experiment data.
            if inside(path, Path(sys.prefix).resolve()): return
            if inside(path, SOURCE/'TA_PDT/configs'): return
            if inside(path, BASE.parent.parent) or inside(path, RUNS):
                self.verify_read(path)
            elif path.suffix in {'.csv','.npz','.npy','.pt','.pth','.pkl','.pickle'}:
                raise ValueError(f'External experiment data forbidden: {path}')

    def finish(self, success, command):
        with self.internal():
            path = self.root/'.artifacts.json'
            old = json.loads(path.read_text()) if path.exists() else {'signature':self.signature, 'files':{}, 'commands':[]}
            if old['signature'] != self.signature: raise ValueError('Run belongs to another protocol')
            old['information_condition'] = self.information_condition
            old['scenario_variant'] = self.scenario_variant
            # Failed command outputs cannot become approved training inputs.
            for f in self.created:
                rel = f.relative_to(self.root).as_posix()
                old['files'].pop(rel, None)
                if success and f.is_file(): old['files'][rel] = digest(f)
            old['commands'].append({'command':command, 'success':success, 'inputs':self.reads})
            path.write_text(json.dumps(old, indent=2), encoding='utf-8')
            self.lock.unlink()

def activate(run, information_condition='full', budget_scale=1., gap_scale=1.):
    global ACTIVE
    if ACTIVE is not None: raise RuntimeError('A scoring runtime is already active')
    import torch
    import numpy.testing  # initialize platform probe before forbidding child processes
    guard = Guard(run, information_condition, budget_scale, gap_scale)
    original_load, original_save = torch.load, torch.save
    def load(f, *a, **kw):
        path = f if isinstance(f, (str, os.PathLike)) else getattr(f, 'name', f)
        if not isinstance(path, (str, os.PathLike)): raise ValueError('Checkpoint must have a registered filesystem path')
        read_signature = guard.verify_read(path)
        value = original_load(f, *a, **kw)
        if not isinstance(value, dict) or value.get('_scoring_protocol') != read_signature:
            raise ValueError('Checkpoint missing/mismatched scoring protocol')
        if value.get('_information_condition') != guard.information_condition:
            raise ValueError('Main/ablation checkpoint information condition mismatch')
        return value
    def save(obj, f, *a, **kw):
        if not isinstance(obj, dict): raise ValueError('Checkpoint payload must be a versioned dictionary')
        obj = dict(obj, _scoring_protocol=guard.signature, _information_condition=guard.information_condition)
        if isinstance(f, (str, os.PathLike)):
            with open(f, 'wb') as handle:
                return original_save(obj, handle, *a, **kw)
        return original_save(obj, f, *a, **kw)
    torch.load, torch.save = load, save
    ACTIVE = guard
    sys.dont_write_bytecode = True
    sys.addaudithook(guard.audit)
    return guard
