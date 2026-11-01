"""Memory caches for the filter banks librosa rebuilds on every call.

A reward needs a few CQTs and mel spectrograms of short windows, and most of their time went
into designing the same filters again. The filters depend only on their parameters, so the
results are identical. librosa is pinned; with another layout the caches are just not used.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module

import numpy as np


class _Array:
    """An array as a dict key."""

    def __init__(self, value: np.ndarray):
        self.value = value
        self._key = (value.shape, value.dtype.str, value.tobytes())

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _Array) and self._key == other._key


def _freeze(x):
    return _Array(x) if isinstance(x, np.ndarray) else x


def _thaw(x):
    return x.value if isinstance(x, _Array) else x


def _copy(result):
    """librosa rescales the returned CQT filters in place: hand out copies."""
    if isinstance(result, tuple):
        return tuple(_copy(r) for r in result)
    return result.copy() if hasattr(result, "copy") else result


def _cached(fn, maxsize: int):
    @lru_cache(maxsize=maxsize)
    def call(args, kwargs):
        return fn(*(_thaw(a) for a in args), **{k: _thaw(v) for k, v in kwargs})

    def wrapper(*args, **kwargs):
        try:
            return _copy(call(tuple(_freeze(a) for a in args),
                        tuple((k, _freeze(v)) for k, v in sorted(kwargs.items()))))
        except TypeError:  # an unhashable argument
            return fn(*args, **kwargs)

    wrapper.cached = True
    return wrapper


def install() -> None:
    """Idempotent."""
    for path, name, size in (("librosa.core.constantq", "__vqt_filter_fft", 1024),
                             ("librosa.filters", "mel", 16)):
        module = import_module(path)
        fn = getattr(module, name, None)
        if fn is not None and not getattr(fn, "cached", False):
            setattr(module, name, _cached(fn, size))
