import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

cmd = [sys.executable, 'eval.py', 'diffusion']
for line in Path('diffusion/results.jsonl').read_text().splitlines():
    expected = json.loads(line)
    args = [expected['solution'], '--split', expected['split']]
    actual = json.loads(subprocess.check_output(cmd + args))
    assert actual['source_bytes'] == expected['source_bytes'] < 400
    assert actual['n'] == 1000
    for key in ('reward', 'mmd2_by_digit'):
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-8)
    print(*args, actual['reward'])

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'invalid.py'
    for source, error in [(' ' * 400, 'maximum is 399'), ('X=0', 'expected real'),
                          ('X=[[float("nan")]*28]*28', 'expected real')]:
        path.write_text(source)
        result = subprocess.run(cmd + [path], capture_output=True, text=True)
        assert result.returncode and error in result.stderr
