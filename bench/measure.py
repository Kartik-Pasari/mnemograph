"""Shared timing and environment metadata for Linux benchmark runs."""

import os
import platform
import sqlite3
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def environment():
    cpu = next(
        line
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {
        "cpu": cpu.split(":", 1)[1].strip(),
        "visible_ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sqlite": sqlite3.sqlite_version,
        "threads": {
            key: os.getenv(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TOKENIZERS_PARALLELISM",
            )
        },
    }


def model_versions():
    return {key: version(key) for key in ("torch", "sentence-transformers", "transformers")}


def timed(fn, *args, **kwargs):
    start = perf_counter_ns()
    value = fn(*args, **kwargs)
    return value, (perf_counter_ns() - start) / 1e6


def percentiles(samples):
    return np.percentile(list(samples), [50, 95]).tolist()
