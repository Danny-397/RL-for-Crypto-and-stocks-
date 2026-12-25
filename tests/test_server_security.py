"""The public lab API refuses input that could harm the server or other visitors."""

from __future__ import annotations

import re
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from rl_trader.evaluation import statistics
from server import app as server_app
from server import stats_api

LAB_JS = (Path(__file__).resolve().parents[1] / "docs" / "lab.js").read_text(encoding="utf-8")


@pytest.fixture
def client():
    server_app.limiter.reset()
    yield server_app.app.test_client()
    server_app.limiter.reset()


@pytest.mark.parametrize("ticker", ["<img src=x onerror=alert(1)>", "A/../B", "A" * 40, "A B"])
def test_only_real_symbols_are_accepted(client, ticker):
    """Experiments are listed to every visitor, so a ticker holding HTML was stored XSS."""
    config = {"market": "stock", "mode": "historical", "ticker": ticker}
    assert client.post("/api/experiments", json={"config": config}).status_code == 400
    assert client.get("/api/live", query_string={"ticker": ticker}).status_code == 400
    assert client.get("/api/perception/quiz", query_string={"ticker": ticker}).status_code == 400


def test_the_notebook_escapes_visitor_text():
    assert "bits.push(escapeHtml(c.ticker))" in LAB_JS
    unescaped = r"""\+ (err\.message \+ ["']<|\(row\.(error|stage))"""
    assert not re.search(unescaped, LAB_JS)


def test_heavy_endpoints_are_rate_limited_per_visitor(client):
    def hit(ip):
        return client.post("/api/power", json={}, headers={"CF-Connecting-IP": ip}).status_code
    limit = int(server_app.HEAVY_LIMIT.split()[0])
    assert 429 not in [hit("198.51.100.1") for _ in range(limit)]
    assert hit("198.51.100.1") == 429
    assert hit("198.51.100.2") != 429


def test_a_full_experiment_queue_turns_new_ones_away(client, monkeypatch):
    monkeypatch.setattr(server_app.MANAGER, "stats",
                        lambda: {"by_status": {"queued": server_app.MAX_QUEUED}})
    assert client.post("/api/experiments", json={}).status_code == 429


def test_resampling_in_blocks_changes_memory_not_results(monkeypatch):
    a, b = np.random.default_rng(1).normal(size=(2, 101))

    def run():
        return (statistics.bootstrap_ci(a, n_boot=3000), statistics.paired_permutation_test(a, b, n_perm=3000),
                stats_api.bootstrap_distribution(a, n_boot=3000))
    whole = run()  # 303,000 cells: one block
    blocks = statistics._chunks
    small = lambda draws, n: blocks(draws, n, max_cells=997)  # noqa: E731
    monkeypatch.setattr(statistics, "_chunks", small)
    monkeypatch.setattr(stats_api, "_chunks", small)
    assert run() == whole


def test_the_largest_statistics_request_fits_in_memory():
    values = list(np.random.default_rng(0).normal(size=1000))
    tracemalloc.start()
    statistics.paired_permutation_test(values, [0.0] * 1000, n_perm=20_000)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 64 * 1024 * 1024
