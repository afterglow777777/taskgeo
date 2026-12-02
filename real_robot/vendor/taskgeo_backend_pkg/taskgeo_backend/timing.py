# -*- coding: utf-8 -*-
"""Module timers.  With ``sync=True`` every boundary waits for the GPU, so a
module's time includes the kernels it launched (default for reporting)."""
import time
from contextlib import contextmanager


class Timer:
    def __init__(self, sync=True):
        self.sync = sync
        self.times = {}
        self._cuda = None

    def _wait(self):
        if not self.sync:
            return
        if self._cuda is None:
            try:
                import torch
                self._cuda = torch.cuda.is_available()
            except Exception:
                self._cuda = False
        if self._cuda:
            import torch
            torch.cuda.synchronize()

    @contextmanager
    def __call__(self, name):
        self._wait()
        t = time.perf_counter()
        try:
            yield
        finally:
            self._wait()
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t
