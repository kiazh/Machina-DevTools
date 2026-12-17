"""Tests for deterministic receipt-backed context compression."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from machina.core.compression import (
    CompressionConfig,
    ContextCompressor,
)
from machina.core.models import ContextChunk

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_chunks() -> list[ContextChunk]:
    """Create a list of sample context chunks (newest first)."""
    now = datetime.now(UTC).replace(tzinfo=None)
    session_id = uuid.uuid4()
    return [
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="user_message",
            payload={"content": "hello"},
            token_count=80,
            created_at=now,
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="assistant_message",
            payload={"content": "Hi there!"},
            token_count=80,
            created_at=now - timedelta(minutes=1),
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="result",
            payload={"tool": "read_file", "status": "ok", "result": "file content here"},
            token_count=80,
            created_at=now - timedelta(minutes=2),
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="tool_call",
            payload={"tool": "read_file", "args": {"path": "/tmp/test"}},
            token_count=80,
            created_at=now - timedelta(minutes=3),
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="memory",
            payload={"content": "User prefers Python"},
            token_count=80,
            created_at=now - timedelta(minutes=4),
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="user_message",
            payload={"content": "what is the weather?"},
            token_count=80,
            created_at=now - timedelta(minutes=5),
        ),
        ContextChunk(
            id=uuid.uuid4(),
            session_id=session_id,
            agent_id="harness",
            chunk_type="assistant_message",
            payload={"content": "I don't know"},
            token_count=80,
            created_at=now - timedelta(minutes=6),
        ),
    ]


# ---------------------------------------------------------------------------
# CompressionConfig Tests
# ---------------------------------------------------------------------------


class TestCompressionConfig:
    """Tests for CompressionConfig dataclass."""

    def test_defaults(self):
        """Legacy LLM/mode switches are removed."""
        config = CompressionConfig()
        assert config.enabled is True
        assert config.threshold == 0.8
        assert config.target_ratio == 0.5
        assert config.preserve_recent == 3
        assert not hasattr(config, "llm_summarize")
        assert not hasattr(config, "mode")

    def test_custom_values(self):
        """Test custom configuration values."""
        config = CompressionConfig(
            enabled=False,
            threshold=0.9,
            target_ratio=0.3,
            preserve_recent=5,
        )
        assert config.enabled is False
        assert config.threshold == 0.9
        assert config.target_ratio == 0.3
        assert config.preserve_recent == 5


# ---------------------------------------------------------------------------
# ContextCompressor Tests
# ---------------------------------------------------------------------------


class TestContextCompressor:
    """Tests for ContextCompressor."""

    @pytest.mark.asyncio
    async def test_compress_empty_chunks(self):
        """Test compressing empty chunk list."""
        compressor = ContextCompressor()
        result = await compressor.acompress([], uuid.uuid4(), "harness")
        assert result.original_count == 0
        assert result.compressed_tokens == 0
        assert result.method == "none"

    @pytest.mark.asyncio
    async def test_compress_few_chunks_no_compression(self, sample_chunks):
        """Test that few chunks (≤ preserve_recent) are not compressed."""
        config = CompressionConfig(preserve_recent=10)
        compressor = ContextCompressor(config=config)
        result = await compressor.acompress(sample_chunks[:3], uuid.uuid4(), "harness")
        assert result.original_count == 0
        assert result.compression_ratio == 1.0
        assert result.method == "none"

    @pytest.mark.asyncio
    async def test_compress_uses_receipts(self, sample_chunks):
        """Older chunks become deterministic typed receipts."""
        config = CompressionConfig(preserve_recent=2)
        compressor = ContextCompressor(config=config)
        result = await compressor.acompress(sample_chunks, uuid.uuid4(), "harness")
        assert result.original_count > 0
        assert result.method == "receipts"
        assert len(result.compressed_chunks) > 0
        summary = next(c for c in result.compressed_chunks if c.chunk_type == "compression_summary")
        assert summary.payload["compaction_mode"] == "receipts"
        body = summary.payload["content"]
        assert "Receipts (oldest -> newest):" in body
        assert "read_file(path=/tmp/test)" in body
        assert "what is the weather?" in body

    @pytest.mark.asyncio
    async def test_compress_receipts_are_deterministic(self, sample_chunks):
        compressor = ContextCompressor(config=CompressionConfig(preserve_recent=2))
        first = await compressor.acompress(sample_chunks, sample_chunks[0].session_id, "harness")
        second = await compressor.acompress(sample_chunks, sample_chunks[0].session_id, "harness")
        assert first.method == second.method == "receipts"
        assert first.compressed_chunks[0].id == second.compressed_chunks[0].id
        assert first.compressed_chunks[0].payload == second.compressed_chunks[0].payload

    @pytest.mark.asyncio
    async def test_receipt_failure_falls_back_to_unchanged(self, sample_chunks, monkeypatch):
        from machina.core.metrics import metrics

        config = CompressionConfig(preserve_recent=2)
        compressor = ContextCompressor(config=config)

        def explode(*_args):
            raise RuntimeError("receipt builder error")

        monkeypatch.setattr(compressor, "_receipt_compress", explode)
        before = metrics.get_counter("diagnostic.failures")
        result = await compressor.acompress(sample_chunks, uuid.uuid4(), "harness")
        assert result.method == "none"
        assert result.original_count == 0
        assert {c.id for c in result.compressed_chunks} == {c.id for c in sample_chunks}
        assert metrics.get_counter("diagnostic.failures") == before + 1

    @pytest.mark.asyncio
    async def test_compress_preserves_recent_chunks(self, sample_chunks):
        """Test that recent chunks are preserved."""
        config = CompressionConfig(preserve_recent=3)
        compressor = ContextCompressor(config=config)
        result = await compressor.acompress(sample_chunks, uuid.uuid4(), "harness")
        # The last 3 chunks should be preserved
        assert len(result.compressed_chunks) >= 3

    def test_identify_tool_pairs(self, sample_chunks):
        """Test tool call/result pair identification."""
        compressor = ContextCompressor()
        pairs = compressor._identify_tool_pairs(sample_chunks)
        # Newest-first history: the completed result precedes its older call.
        assert pairs == {2: 3, 3: 2}


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


class TestCompressionIntegration:
    """Integration tests for compression with other components."""

    def test_config_from_global_config(self):
        """No legacy LLM keys remain in global config."""
        from machina.core.config import DEFAULTS, config

        assert "compression_llm_summarize" not in DEFAULTS
        assert "compression_mode" not in DEFAULTS
        comp_config = CompressionConfig(
            enabled=config.get("compression_enabled"),
            threshold=config.get("compression_threshold"),
            target_ratio=config.get("compression_target_ratio"),
            preserve_recent=config.get("compression_preserve_recent"),
        )
        assert comp_config.enabled is True
        assert comp_config.threshold == 0.8
        assert comp_config.target_ratio == 0.5


# ---------------------------------------------------------------------------
# R4-011 E2E: compaction keeps delegated result text (real DB)
# ---------------------------------------------------------------------------

_CHILD_MARKER = "R4-011 delegated child output: 7af3 checks passed"


@pytest_asyncio.fixture
async def live_db():
    """Connect the shared DB to MACHINA_TEST_DATABASE_URL (skip when absent)."""
    if not os.environ.get("MACHINA_TEST_DATABASE_URL"):
        pytest.skip("MACHINA_TEST_DATABASE_URL not set")
    from machina.db.connection import db

    await db.connect()
    yield db
    await db.close()


async def test_compressible_token_usage_excludes_documents(live_db):
    from machina.core.context import context_manager
    from machina.core.session import session_manager

    session = await session_manager.create(title="compressible-scope", agent_id="harness")
    try:
        await context_manager.add_chunk(
            session.id, "harness", "user_message", {"content": "talk"}, token_count=5
        )
        await context_manager.add_chunk(
            session.id, "harness", "document", {"content": "indexed"}, token_count=999
        )
        assert await context_manager.get_compressible_token_usage(session.id) == 5
        assert await context_manager.get_token_usage(session.id) == 1004
        assert [
            chunk.chunk_type
            for chunk in await context_manager.get_all_chunks(
                session.id, include_documents=False
            )
        ] == ["user_message"]
    finally:
        await live_db.execute("DELETE FROM sessions WHERE id = $1", session.id)


async def test_e2e_compaction_keeps_delegated_result_text(live_db, monkeypatch):
    """Real DB + receipt compaction preserves delegated result receipts."""
    from machina import services as svc
    from machina.core.config import config
    from machina.core.context import context_manager
    from machina.core.session import session_manager

    monkeypatch.setattr(config, "compression_preserve_recent", 1)

    session = await session_manager.create(title="r4-011-compaction", agent_id="harness")
    try:
        oldest = await context_manager.add_chunk(
            session.id, "harness", "user_message", {"content": "please delegate"}, token_count=5
        )
        delegated = await context_manager.add_chunk(
            session.id,
            "researcher",
            "result",
            {"agent": "researcher", "content": f"[researcher] {_CHILD_MARKER}"},
            token_count=120,
        )
        newest = await context_manager.add_chunk(
            session.id, "harness", "user_message", {"content": "continue"}, token_count=5
        )
        # Deterministic recency: add_chunk has no created_at argument.
        now = datetime.now(UTC).replace(tzinfo=None)
        for chunk, age in ((newest, 0), (delegated, 1), (oldest, 2)):
            await live_db.execute(
                "UPDATE context_chunks SET created_at = $2 WHERE id = $1",
                chunk.id,
                now - timedelta(seconds=age),
            )

        outcome = await svc.compress_session_with_status(session)
        assert outcome.status == "completed"
        assert outcome.result is not None
        assert outcome.result.method == "receipts"

        summaries = [
            c
            for c in await context_manager.get_all_chunks(session.id)
            if c.chunk_type == "compression_summary"
        ]
        assert len(summaries) == 1
        assert _CHILD_MARKER in summaries[0].payload["content"]
    finally:
        await live_db.execute("DELETE FROM sessions WHERE id = $1", session.id)
