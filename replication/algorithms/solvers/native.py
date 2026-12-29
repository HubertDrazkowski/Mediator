"""Optional explicit build of the C++17 solvers. No compilation on import."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import weakref
import numpy as np


SOURCE = Path(__file__).with_name('cpp')
ROOT = Path(__file__).resolve().parents[3]


def binary():
    """Changing solver source or architecture invalidates old libraries."""
    digest = hashlib.sha256()
    for path in sorted([*SOURCE.glob('*.cpp'), *SOURCE.glob('*.hpp')]):
        digest.update(path.read_bytes())
    for name in ('online_mediator.cpp','baselines.cpp'):
        digest.update((ROOT/'extended'/name).read_bytes())
    name = f"ct-{sys.platform}-{platform.machine()}-{digest.hexdigest()[:16]}.so"
    return ROOT / 'build' / name


def build():
    if sys.platform == 'darwin':
        libraries = ['-framework', 'Accelerate']
    elif sys.platform.startswith('linux'):
        libraries = ['-llapack', '-lblas']
    else:
        raise RuntimeError('Optional native build supports macOS and Linux. Use the NumPy engine here.')
    out = binary()
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix('.tmp.so')
    libraries = shlex.split(os.environ.get('BLAS_LIBS','')) or libraries
    compiler = shlex.split(os.environ.get('CXX','c++'))
    flags = shlex.split(os.environ.get('CXXFLAGS',''))
    subprocess.run([*compiler, *flags, '-I', str(SOURCE), '-std=c++17', '-O3', '-fPIC', '-shared',
                    str(SOURCE / 'native.cpp'), *libraries, '-o', str(tmp)], check=True)
    ct.CDLL(str(tmp))  # Verify dependencies before selecting this engine.
    tmp.replace(out)
    print(f'Built {out.name}. New plans will select the native engine.')


@lru_cache(maxsize=1)
def _load():
    lib = ct.CDLL(str(binary()))
    lib.ct_create.argtypes = [ct.c_int]*3 + [ct.c_double]*2 + [ct.c_int, ct.c_char_p]
    lib.ct_create.restype = ct.c_void_p
    lib.ct_step.argtypes = [ct.c_void_p]*3 + [ct.c_int, ct.c_void_p, ct.c_int,
                                               ct.c_double, ct.c_void_p, ct.c_char_p]
    lib.ct_step.restype = ct.c_int
    lib.ct_free.argtypes = [ct.c_void_p]
    lib.ct_free.restype = None
    return lib


class Native:
    """One solver per trajectory. Only contiguous, validated arrays enter C++."""
    def __init__(self, n, m, kind, tau, c, grouped):
        self.lib = _load()
        self.n, self.m = n, m
        self.stats = np.zeros(4)
        self.err = ct.create_string_buffer(256)
        self.handle = self.lib.ct_create(n, m, ('rv', 'frv', 'iw').index(kind),
                                         tau, c, grouped, self.err)
        if not self.handle:
            raise RuntimeError(self.err.value.decode())
        self._release = weakref.finalize(self, self.lib.ct_free, self.handle)

    def call(self, M, L, t, p, z=-1, loss=0.):
        if (M.shape != (self.m, self.n) or L.shape != (self.n,) or p.shape != L.shape
                or not -1 <= z < self.m or not 1 <= t < 2**31
                or any(x.dtype != np.float64 or not x.flags.c_contiguous for x in (M,L,p))
                or not L.flags.writeable or (z == -1 and not p.flags.writeable)):
            raise ValueError('Invalid native solver input')
        status = self.lib.ct_step(self.handle, M.ctypes.data, L.ctypes.data, t,
                                  p.ctypes.data, z, loss, self.stats.ctypes.data, self.err)
        if status:
            raise RuntimeError(self.err.value.decode())
        return self.stats
