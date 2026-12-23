"""Offline checks of installed commands, threaded HTTP and actual SDK pipes."""

import asyncio
import json
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mnemograph import MemoryEngine
from mnemograph.api import MAX_BODY, create_app
from mnemograph.embeddings import ModelIdentity

NOTE = {"source_key": "design/1", "text": "Relay uses Cache."}


def cli(db, *args, status=0):
    command = Path(sysconfig.get_path("scripts")) / "mnemograph"
    run = subprocess.run(
        [command, "--db", db, *args], check=False, capture_output=True, text=True, timeout=20
    )
    assert run.returncode == status, run.stderr
    if status:
        assert not run.stdout
    return json.loads(run.stderr if status else run.stdout)


def test_installed_console_and_restart(tmp_path):
    db = tmp_path / "cli.db"
    assert cli(db, "init")["documents"] == 0
    path = tmp_path / "note"
    path.write_text(NOTE["text"])
    key = ("--source", NOTE["source_key"])
    assert cli(db, "remember", *key, "--file", path)["changed"]
    assert not cli(db, "remember", *key, "--text", NOTE["text"])["changed"]
    assert cli(db, "stats")["documents"] == 1
    assert cli(db, "get", *key)["raw_text"] == NOTE["text"]
    assert (
        cli(db, "recall", "--query", "Relay", "--top-k", "1", "--json")["hits"][0]["chunk_id"] == 1
    )
    assert cli(db, "graph")["edges"][0]["predicate"] == "uses"
    assert cli(db, "rebuild") == {"generation": 1}
    path.write_bytes(b"x" * 2_000_001)
    assert cli(db, "remember", *key, "--file", path, status=1)["code"] == "invalid_input"
    assert (
        cli(db, "recall", "--query", "Relay", "--mode", "dense", status=1)["code"]
        == "invalid_input"
    )
    assert cli(db, "forget", *key) == {"generation": 2}
    assert cli(db, "get", *key, status=1)["code"] == "not_found"


def test_other_process_cannot_open_owner(store):
    assert cli(store.config.path, "stats", status=1)["code"] == "database_busy"


@pytest.fixture
def client(store):
    with TestClient(create_app(MemoryEngine(store)), base_url="http://127.0.0.1:8000") as http:
        yield http


def test_http_lifecycle_and_graph(client):
    assert client.get("/health").json() == {"ready": True, "dense_enabled": False}
    for url in ("/", "/viewer.js", "/viewer.css", "/openapi.json"):
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
    assert "innerHTML" not in client.get("/viewer.js").text
    receipt = client.post("/v1/memories", json=NOTE).json()
    assert receipt == {"generation": 1, "changed": True, "revision": 1, "id": 1}
    assert not client.post("/v1/memories", json=NOTE).json()["changed"]
    assert client.get("/v1/memories/1").json()["source_key"] == "design/1"
    graph = client.get("/v1/graph?limit=1").json()
    assert graph["truncated"] and len(graph["nodes"]) == 1 and not graph["edges"]
    graph = client.get("/v1/graph").json()
    assert graph["edges"][0]["chunk_id"] == 1
    assert not graph["truncated"]
    text = "Relay <img src=x onerror=alert(1)>"
    update = client.post("/v1/memories", json={**NOTE, "text": text}).json()
    assert update["id"] == 1 and update["revision"] == 2
    hit = client.post("/v1/recall", json={"query": "Relay"}).json()["hits"][0]
    assert hit["text"] == text and hit["chunk_id"] != 1
    assert client.get("/v1/graph").json()["edges"] == []
    assert client.delete("/v1/memories/1").json() == {"generation": 3}
    assert client.get("/v1/memories/1").status_code == 404
    assert client.delete("/v1/memories/1").status_code == 404
    assert client.get("/v1/stats").json()["documents"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"query": " "},
        {"query": "x" * 4097},
        {"k": True},
        {"k": 31},
        {"k": "5"},
        {"mode": "unknown"},
        {"use_ann": True},
        {"exact_fallback": True},
        {"mode": "hybrid"},
        {"extra": "private_input"},
    ],
)
def test_invalid_recall(client, bad):
    response = client.post("/v1/recall", json={"query": "x", **bad})
    assert response.status_code == 422 and "private_input" not in response.text


def test_request_limits_and_errors(client):
    for url in ("/v1/graph?limit=101", "/v1/memories/0", f"/v1/memories/{2**63}"):
        assert client.get(url).status_code == 422
    for invalid in (
        {"source_key": "猫" * 1500},
        {"text": " "},
        {"text": 3},
        {"text": "猫" * 670000},
    ):
        assert client.post("/v1/memories", json={**NOTE, **invalid}).status_code == 422
    for body, status in [(b"{", 422), (b"x" * (MAX_BODY + 1), 413)]:
        response = client.post(
            "/v1/memories", content=body, headers={"content-type": "application/json"}
        )
        assert response.status_code == status
    assert client.get("/v1/stats").json()["generation"] == 0


def test_concurrent_revisions(client):
    def replace(i):
        return client.post("/v1/memories", json={**NOTE, "text": f"Relay {i}"}).json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(replace, range(10)))
    assert sorted(r["generation"] for r in receipts) == list(range(1, 11))
    assert all(r["generation"] == r["revision"] for r in receipts)
    assert client.post("/v1/recall", json={"query": "Relay"}).json()["generation"] == 10


def test_dirty_write_not_reported_as_rollback(store, monkeypatch):
    engine = MemoryEngine(store)

    def fail(*args):
        raise RuntimeError("private_failure")

    monkeypatch.setattr(engine._lexical, "insert", fail)
    with TestClient(create_app(engine), base_url="http://localhost") as client:
        response = client.post("/v1/memories", json=NOTE)
        assert response.status_code == 503 and "private_failure" not in response.text
        assert response.json()["code"] == "committed_index_failed"
        assert response.json()["generation"] == 1
        assert client.get("/v1/memories/1").status_code == 200
        assert client.get("/health").status_code == client.get("/v1/graph").status_code == 503
        assert client.post("/v1/recall", json={"query": "Relay"}).json()["code"] == "indexes_dirty"
        engine.rebuild_indexes()
        assert not client.post("/v1/memories", json=NOTE).json()["changed"]


def test_http_hybrid_trace(store):
    class OfflineTestProvider:
        identity = ModelIdentity("offline-test-interface", "v1", "fixture", 2)

        def encode_batch(self, texts):
            return [[1, 0] for _ in texts]

    engine = MemoryEngine(store, provider=OfflineTestProvider())
    with TestClient(create_app(engine), base_url="http://localhost") as client:
        client.post("/v1/memories", json=NOTE)
        result = client.post(
            "/v1/recall",
            json={"query": "Relay", "mode": "hybrid", "use_ann": True, "exact_fallback": True},
        ).json()
        assert result["generation"] == result["dense_search"]["generation"] == 1
        trace = result["hits"][0]["trace"]
        assert trace["path"][0]["chunk_id"] == trace["support"][0]["chunk_id"] == 1


def test_mcp_protocol_and_restart(tmp_path):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mnemograph.cli", "--db", str(tmp_path / "stdio.db"), "mcp"],
    )

    async def connect(first):
        async with (
            stdio_client(params) as streams,
            ClientSession(*streams, read_timeout_seconds=timedelta(seconds=15)) as client,
        ):
            assert (await client.initialize()).serverInfo.name == "mnemograph"
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"remember", "recall", "forget"}
            if first:
                invalid = await client.call_tool("remember", {**NOTE, "unknown": "private_input"})
                assert invalid.isError and "private_input" not in str(invalid)
                saved = await client.call_tool("remember", NOTE)
                assert not saved.isError and saved.structuredContent["generation"] == 1
                return
            recalled = await client.call_tool("recall", {"query": "Relay"})
            assert recalled.structuredContent["hits"][0]["text"] == NOTE["text"]
            key = {"source_key": NOTE["source_key"]}
            removed = await client.call_tool("forget", key)
            assert removed.structuredContent["generation"] == 2
            missing = await client.call_tool("forget", key)
            assert missing.isError and missing.structuredContent["code"] == "not_found"

    asyncio.run(connect(True))
    asyncio.run(connect(False))


def test_mcp_committed_forget_and_dirty_gate(store, monkeypatch):
    from mcp.shared.memory import create_connected_server_and_client_session

    from mnemograph.mcp_server import create_server

    engine = MemoryEngine(store)
    engine.remember(**NOTE)

    def fail(*args):
        raise RuntimeError("private_failure")

    monkeypatch.setattr(engine._lexical, "delete", fail)

    async def check():
        async with create_connected_server_and_client_session(create_server(engine)) as client:
            deleted = await client.call_tool("forget", {"source_key": NOTE["source_key"]})
            assert deleted.isError and "private_failure" not in str(deleted)
            assert deleted.structuredContent["code"] == "committed_index_failed"
            assert deleted.structuredContent["generation"] == 2
            blocked = await client.call_tool("recall", {"query": "Relay"})
            assert blocked.isError and blocked.structuredContent["code"] == "indexes_dirty"

    asyncio.run(check())
    assert engine.stats().documents == 0


def test_cli_reports_committed_generation(tmp_path, monkeypatch, capsys):
    from mnemograph.cli import main
    from mnemograph.lexical import LexicalIndex

    def fail(*args):
        raise RuntimeError("private_failure")

    db = tmp_path / "broken.db"
    monkeypatch.setattr(LexicalIndex, "insert", fail)
    monkeypatch.setattr(
        sys, "argv", ["mnemograph", "--db", str(db), "remember", "--source", "a", "--text", "Relay"]
    )
    assert main() == 1
    error = json.loads(capsys.readouterr().err)
    assert error["generation"] == 1 and error["code"] == "committed_index_failed"
    assert cli(db, "get", "--source", "a")["raw_text"] == "Relay"


@pytest.mark.parametrize("host", ["localhost", "LOCALHOST:8000", "127.0.0.1:18764", "[::1]:8000"])
def test_loopback_hosts_including_forwarded_docker_port(client, host):
    assert client.get("/health", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "host",
    ["example.invalid", "localhost.example", "127.0.0.1:8000@other", "0.0.0.0", "[::1]:65536"],
)
def test_invalid_host_blocked_before_mutation(client, host):
    response = client.post("/v1/memories", json=NOTE, headers={"Host": host})
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_host"
    assert host not in response.text
    assert client.get("/v1/stats").json()["generation"] == 0


@pytest.mark.parametrize("body", [b'{"text":"\xff"}', b'{"private_input":', b"", b"[" * 1500])
def test_malformed_json_has_safe_failure_contract(client, body):
    response = client.post(
        "/v1/memories", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert set(response.json()) == {"code", "message", "generation"}
    assert response.json()["code"] == "invalid_input"
    assert "private_input" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/v1/stats").json()["generation"] == 0


def test_second_cli_owner_rejected_through_symlink(store):
    alias = store.config.path.with_name("alias.db")
    alias.symlink_to(store.config.path)
    assert cli(alias, "stats", status=1)["code"] == "database_busy"


def test_duplicate_host_headers_rejected(client):
    schema = client.get("/openapi.json").json()
    assert "400" in schema["paths"]["/v1/memories"]["post"]["responses"]
    response = client.get("/health", headers=[("host", "localhost"), ("host", "127.0.0.1")])
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_host"
