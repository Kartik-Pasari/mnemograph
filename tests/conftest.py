from pathlib import Path

import pytest

from mnemograph import DatabaseConfig, SQLiteMemoryStore


@pytest.fixture
def store(tmp_path: Path):
    instance = SQLiteMemoryStore(DatabaseConfig(tmp_path / "memory.db"))
    try:
        yield instance
    finally:
        instance.close()

