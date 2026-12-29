"""Build the simulation loops for the 70-graph, incidence and STAR experiments."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
HEADERS = HERE.parent / 'replication/algorithms/solvers/cpp'
DIRECTORY = HERE.parent / 'build/extended'


def build():
    """Compile from source once per compiler, platform, dependency and code version."""
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    mac = sys.platform == 'darwin'
    flags = ['-std=c++17', '-O3', '-fPIC', '-I', str(HEADERS)]
    blas = ['-framework', 'Accelerate'] if mac else ['-llapack', '-lblas']
    if 'BLAS_LIBS' in os.environ:
        blas = shlex.split(os.environ['BLAS_LIBS'])
    include = Path(np.get_include())
    flags += ['-I', str(include), '-I', sysconfig.get_path('include')]
    flags += shlex.split(os.environ.get('CXXFLAGS', ''))
    npyrandom = include.parent.parent / 'random/lib/libnpyrandom.a'
    npymath = include.parent / 'lib/libnpymath.a'
    if not (npyrandom.is_file() and npymath.is_file()):
        raise RuntimeError('NumPy development libraries required. Install the tested NumPy wheel.')
    link = [str(npyrandom), str(npymath), *blas]
    if mac:
        link.extend(['-undefined', 'dynamic_lookup'])
    sources = sorted(HERE.glob('*.cpp'))
    key = hashlib.sha256()
    for path in [*sources, HEADERS/'smooth.hpp', HEADERS/'ito.hpp', Path(__file__)]:
        key.update(path.read_bytes())
    key.update(repr((compiler, flags, link, np.__version__, sys.version)).encode())
    key.update(subprocess.check_output([*compiler, '--version']))
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    lib = DIRECTORY / ('experiments-' + key.hexdigest()[:16] + '.so')
    if lib.exists():
        return lib
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as folder:
        objects = []
        for source in sources:
            obj = Path(folder) / (source.stem + '.o')
            mode = ['-ffp-contract=off'] if source.stem in ('stochastic', 'phase') else []
            subprocess.run([*compiler, *flags, *mode, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        target = Path(folder) / lib.name
        subprocess.run([*compiler, '-shared', *objects, *link, '-o', str(target)], check=True)
        target.replace(lib)
    return lib


@lru_cache(maxsize=1)
def library(path):
    dll = ct.CDLL(str(path))
    i, d, p = ct.c_int, ct.c_double, ct.c_void_p
    for name, signature in {
        'runref': [i]*5 + [p]*10,
        'runonline': [i]*5 + [p]*9,
        'tsallis': [i]*6 + [d]*2 + [p]*10,
        'run_transpose': [i]*3 + [p]*6,
        'stoch': [i]*7 + [p]*8,
        'sample': [i]*5 + [p]*12 + [d],
        'baseline': [i]*8 + [p]*11,
    }.items():
        f = getattr(dll, name)
        f.argtypes = signature
        f.restype = d if name == 'stoch' else i
    return dll

