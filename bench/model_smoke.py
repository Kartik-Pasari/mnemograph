"""Opt-in CPU integration check with the cached, pinned MiniLM model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore, ValidationError
from mnemograph.embeddings import MiniLM, encode


def main() -> None:
    provider = MiniLM()
    vectors = encode(provider, ["Relay uses Redis.", "Invoices are archived at midnight."])
    assert vectors.shape == (2, 384) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    encode(provider, ["cache " * 254])  # plus CLS and SEP
    with TemporaryDirectory() as tmp:
        config = DatabaseConfig(Path(tmp) / "smoke.db")
        with SQLiteMemoryStore(config) as store:
            engine = MemoryEngine(store, provider=provider)
            first = engine.remember("cache", "Relay uses Redis.")
            engine.remember("billing", "Invoices are archived at midnight.")
            before = engine.search_dense("What cache does Relay use?")
            assert before.hits[0].chunk_id == first.document.chunks[0].id
            ann = engine.search_dense("Relay uses Redis.", use_ann=True)
            assert ann.hits[0].chunk_id == before.hits[0].chunk_id
            for operation in (engine.search_dense, lambda text: engine.remember("cache", text)):
                try:
                    operation("cache! " * 128)
                except ValidationError as error:
                    assert "258 tokens exceed 256" in str(error)
                else:
                    raise AssertionError("oversize input was accepted")
            assert store.stats().generation == before.generation
        with SQLiteMemoryStore(config) as store:
            engine = MemoryEngine(store, provider=provider)
            assert engine.search_dense("What cache does Relay use?") == before
            assert engine.search_dense("Relay uses Redis.", use_ann=True) == ann
    print("MiniLM CPU: batch, norms, token limits, atomic rejection, exact and LSH restart passed")


if __name__ == "__main__":
    main()
