import pytest
from test_isolation_scenarios import IDENTITY, table

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import IsolationLevel, KernelSource


def test_restricted_filesystem_has_no_arrow_inputs():
    import hashlib
    import json

    import pyarrow as pa
    from test_isolation_scenarios import executor

    from joseph_alpha.errors import KernelFailure

    try:
        e = executor(IsolationLevel.RESTRICTED)
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    e.timeout_s = 60
    input_table = table()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, input_table.schema) as writer:
        writer.write_table(input_table)
    data = sink.getvalue().to_pybytes()
    prefixes = [target for _, target, mode in e.mounts if mode == "ro"]
    source = f"""import hashlib, json, os, stat
length = {len(data)}
digest = {hashlib.sha256(data).hexdigest()!r}
prefixes = {prefixes!r}
matches = []
for root, dirs, files in os.walk('/', followlinks=False):
 if root == '/': dirs[:] = [d for d in dirs if d not in ('proc', 'sys', 'dev')]
 dirs[:] = [d for d in dirs if os.path.join(root, d) not in prefixes]
 for name in files:
  path = os.path.join(root, name)
  if path in prefixes or path == '/candidate/kernel.py': continue
  try:
   info = os.stat(path)
   if stat.S_ISREG(info.st_mode) and info.st_size == length:
    with open(path, 'rb') as f:
     if hashlib.sha256(f.read()).hexdigest() == digest: matches.append(path)
  except OSError: pass
for base in ('/tmp', os.getcwd(), '/home', '/candidate'):
 for root, dirs, files in os.walk(base, followlinks=False):
  dirs[:] = [d for d in dirs if os.path.join(root, d) not in prefixes]
  assert not any(f.endswith(('.arrow', '.feather', '.arrows', '.ipc')) for f in files), root
writes = []
for prefix in prefixes:
 try:
  with open(os.path.join(prefix, '.isolation-write-probe'), 'x') as f: f.write('probe')
 except OSError: writes.append(False)
 else:
  os.unlink(os.path.join(prefix, '.isolation-write-probe'))
  writes.append(True)
raise Exception(json.dumps({{'matches': matches, 'writes': writes}}))
"""
    with pytest.raises(KernelFailure) as caught:
        e.compute(input_table, KernelSource(source), expected_identity=IDENTITY)
    report = json.loads(caught.value.child_message)
    assert report["matches"] == []
    assert report["writes"] == [False] * len(prefixes)
    assert all(mode == "ro" for _, _, mode in e.last_receipt["mounts"])
