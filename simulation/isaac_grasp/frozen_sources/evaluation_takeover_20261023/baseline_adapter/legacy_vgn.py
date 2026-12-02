# Extracted without changing native calculation nodes. See extraction_receipt.json.
import argparse

import random

import time

import traceback

from multiprocessing.connection import Listener

from types import SimpleNamespace

import numpy as np

class GridVolume:
    def __init__(self, grid, size):
        self.grid = np.asarray(grid, dtype=np.float32)
        if self.grid.shape != (1, 40, 40, 40):
            raise ValueError("VGN requires exactly (1,40,40,40)")
        self.size = float(size)
        self.voxel_size = self.size / 40

    def get_grid(self):
        return self.grid

