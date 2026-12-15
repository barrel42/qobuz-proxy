"""Tests for stream diagnostics and the read-ahead buffer in AudioProxyServer.

Covers the skip-diagnosis work on the Pi:
- the Sonos probe pattern must not surface as a "dropped mid-stream" warning;
- slow upstream reads (invisible CDN hiccups below the 30 s read timeout) and
  slow renderer writes must be logged;
- the read-ahead buffer decouples the CDN leg from the renderer leg.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import aiohttp
from aiohttp import web

from qobuz_proxy.backends.dlna.proxy_server import (
    PROBE_FOLLOWUP_WINDOW_SECONDS,
    AudioProxyServer,
)

PAYLOAD = bytes(range(256)) * 1024  # 256 KiB deterministic payload
ABORT_AFTER = 100_000


def _free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _make_proxy(provider, **kwargs) -> AudioProxyServer:
    return AudioProxyServer(url_provider=provider, host="127.0.0.1", port=_free_port(), **kwargs)


class SimpleUpstream:
    """Fake CDN serving one payload; records how it was asked for it."""

    def __init__(self, body: bytes, chunk_delay: float = 0.0):
        self.body = body
        self.chunk_delay = chunk_delay  # delay before the 2nd 64KB chunk
        self.range_headers: list = []
        self._runner = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        rng = request.headers.get("Range")
        self.range_headers.append(rng)
        start = 0
        if rng:
            start = int(rng.removeprefix("bytes=").split("-")[0] or 0)
        body = self.body[start:]

        headers = {"Accept-Ranges": "bytes", "Content-Length": str(len(body))}
        if rng:
            headers["Content-Range"] = f"bytes {start}-{len(self.body) - 1}/{len(self.body)}"
        resp = web.StreamResponse(status=206 if rng else 200, headers=headers)
        await resp.prepare(request)
        chunk = 64 * 1024
        first = True
        for i in range(0, len(body), chunk):
            if not first and self.chunk_delay:
                await asyncio.sleep(self.chunk_delay)
            first = False
            await resp.write(body[i : i + chunk])
        await resp.write_eof()
        return resp

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/file", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        port = _free_port()
        site = web.TCPSite(self._runner, "127.0.0.1", port)
        await site.start()
        return f"http://127.0.0.1:{port}/file"

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()


class FlakyUpstream:
    """Fake CDN that aborts the first full-body request mid-stream.

    Subsequent requests (Range resumes) are served completely.
    """

    def __init__(self):
        self.range_headers: list = []
        self._aborted_once = False
        self._runner = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        rng = request.headers.get("Range")
        self.range_headers.append(rng)
        start = 0
        if rng:
            start = int(rng.removeprefix("bytes=").split("-")[0] or 0)
        body = PAYLOAD[start:]

        if rng is None and not self._aborted_once:
            self._aborted_once = True
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Length": str(len(body)), "Accept-Ranges": "bytes"},
            )
            await resp.prepare(request)
            await resp.write(body[:ABORT_AFTER])
            assert request.transport is not None
            request.transport.close()
            return resp

        headers = {"Accept-Ranges": "bytes", "Content-Length": str(len(body))}
        status = 200
        if rng:
            status = 206
            headers["Content-Range"] = f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"
        return web.Response(status=status, body=body, headers=headers)

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/file", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        port = _free_port()
        site = web.TCPSite(self._runner, "127.0.0.1", port)
        await site.start()
        return f"http://127.0.0.1:{port}/file"

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()


def _short_drop(server: AudioProxyServer, proxy_key: str = "42") -> None:
    """Record a short full-body GET the way _proxy_stream would."""
    track = server._tracks[proxy_key]
    server._log_stream_end(
        track=track,
        proxy_key=proxy_key,
        bytes_sent=131_257,
        expected_bytes=33_796_313,
        elapsed=0.1,
        is_range=False,
        completed=False,
    )


LOGGER = "qobuz_proxy.backends.dlna.proxy_server"


class TestProbePatternWarning:
    """A quick re-request after a short full-body GET is a probe, not a drop."""

    async def test_followup_request_downgrades_warning_to_debug(self, caplog):
        provider = MagicMock()
        server = _make_proxy(provider)
        server.register_track("42", "http://cdn/file", "audio/flac")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            _short_drop(server)
            # The renderer re-opens the same URL right away (Sonos startup)
            server._note_followup_request("42")

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == []
        assert any("probe pattern" in r.getMessage() for r in caplog.records)

    async def test_two_probes_then_followup_both_downgraded(self, caplog):
        """Sonos aborts two startup GETs before the Range request — both benign."""
        provider = MagicMock()
        server = _make_proxy(provider)
        server.register_track("42", "http://cdn/file", "audio/flac")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            _short_drop(server)
            _short_drop(server)
            server._note_followup_request("42")

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == []
        assert sum(1 for r in caplog.records if "probe pattern" in r.getMessage()) == 2

    async def test_genuine_drop_still_warns_after_probe_window(self, caplog):
        provider = MagicMock()
        server = _make_proxy(provider)
        server.register_track("42", "http://cdn/file", "audio/flac")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            _short_drop(server)
            await asyncio.sleep(PROBE_FOLLOWUP_WINDOW_SECONDS + 0.1)

        assert any(
            r.levelno == logging.WARNING and "Renderer dropped track" in r.getMessage()
            for r in caplog.records
        )

    async def test_unrelated_request_does_not_resolve_pending_warning(self, caplog):
        """A follow-up for another track must not silence the drop warning."""
        provider = MagicMock()
        server = _make_proxy(provider)
        server.register_track("42", "http://cdn/file", "audio/flac")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            _short_drop(server, proxy_key="42")
            server._note_followup_request("99")
            await asyncio.sleep(PROBE_FOLLOWUP_WINDOW_SECONDS + 0.1)

        assert any(
            r.levelno == logging.WARNING and "Renderer dropped track" in r.getMessage()
            for r in caplog.records
        )

    async def test_completed_and_range_streams_never_hold_back_warnings(self, caplog):
        """The hold-back only applies to short full-body GETs."""
        provider = MagicMock()
        server = _make_proxy(provider)
        track = server.register_track("42", "http://cdn/file", "audio/flac")
        registered = server._tracks["42"]
        assert track.startswith("http://")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            # A range request that disconnects early: seek, not a drop
            server._log_stream_end(
                track=registered,
                proxy_key="42",
                bytes_sent=100,
                expected_bytes=1000,
                elapsed=0.1,
                is_range=True,
                completed=False,
            )
        assert not server._pending_drop_logs


async def test_probe_pattern_e2e_never_warns(caplog):
    """E2E: a Sonos-style probe sequence (open, abort, re-open) logs no warning."""
    body = bytes(4 * 1024 * 1024)  # 4 MB: the abort must become visible server-side
    upstream = SimpleUpstream(body)
    upstream_url = await upstream.start()

    provider = MagicMock()
    provider.get_streaming_url = AsyncMock(return_value=upstream_url)
    proxy = _make_proxy(provider)
    await proxy.start()
    try:
        proxy.register_track("42", upstream_url, "audio/flac")
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Probe: read a bit, then abort like Sonos does
            async with session.get(f"http://127.0.0.1:{proxy._port}/audio/42.flac") as resp:
                assert resp.status == 200
                await resp.content.read(65536)
            # Re-open immediately and stream the whole track
            async with session.get(f"http://127.0.0.1:{proxy._port}/audio/42.flac") as resp:
                assert await resp.read() == body
        # Past the probe window: still no drop warning
        await asyncio.sleep(PROBE_FOLLOWUP_WINDOW_SECONDS + 0.2)
        warnings = [
            r
            for r in caplog.records
            if r.levelno >= logging.WARNING and "Renderer dropped track" in r.getMessage()
        ]
        assert warnings == []
    finally:
        await proxy.stop()
        await upstream.stop()


async def test_upstream_stall_is_logged(monkeypatch, caplog):
    """A CDN pause below the read timeout must become visible in the logs."""
    monkeypatch.setattr("qobuz_proxy.backends.dlna.proxy_server.SLOW_UPSTREAM_READ_SECONDS", 0.05)
    upstream = SimpleUpstream(PAYLOAD, chunk_delay=0.15)
    upstream_url = await upstream.start()

    provider = MagicMock()
    provider.get_streaming_url = AsyncMock(return_value=upstream_url)
    proxy = _make_proxy(provider)
    await proxy.start()
    try:
        proxy.register_track("42", upstream_url, "audio/flac")
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"http://127.0.0.1:{proxy._port}/audio/42.flac") as resp:
                assert await resp.read() == PAYLOAD
    finally:
        await proxy.stop()
        await upstream.stop()

    assert any(
        r.levelno == logging.WARNING and "Upstream stall" in r.getMessage() for r in caplog.records
    )


async def test_slow_client_write_is_logged(monkeypatch, caplog):
    """A renderer that stops reading must become visible in the logs."""
    monkeypatch.setattr("qobuz_proxy.backends.dlna.proxy_server.SLOW_CLIENT_WRITE_SECONDS", 0.1)
    body = bytes(4 * 1024 * 1024)  # 4 MB: writes must back up past socket buffers
    upstream = SimpleUpstream(body)
    upstream_url = await upstream.start()

    provider = MagicMock()
    provider.get_streaming_url = AsyncMock(return_value=upstream_url)
    proxy = _make_proxy(provider)
    await proxy.start()
    try:
        proxy.register_track("42", upstream_url, "audio/flac")
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"http://127.0.0.1:{proxy._port}/audio/42.flac") as resp:
                # Read one chunk, then stall like an overwhelmed renderer
                first = await resp.content.read(65536)
                await asyncio.sleep(0.25)
                rest = await resp.read()
                assert first + rest == body
    finally:
        await proxy.stop()
        await upstream.stop()

    assert any(
        r.levelno == logging.WARNING and "Renderer slow to consume" in r.getMessage()
        for r in caplog.records
    )


async def test_resume_offset_counts_buffered_bytes():
    """The reconnect Range must resume from the byte *read*, which runs ahead
    of the byte delivered to the client when the read-ahead buffer is full."""
    upstream = FlakyUpstream()
    upstream_url = await upstream.start()

    provider = MagicMock()
    provider.get_streaming_url = AsyncMock(return_value=upstream_url)
    proxy = _make_proxy(provider, readahead_bytes=64 * 1024)  # force tight buffer
    await proxy.start()
    try:
        proxy.register_track("42", upstream_url, "audio/flac")
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"http://127.0.0.1:{proxy._port}/audio/42.flac") as resp:
                assert await resp.read() == PAYLOAD
    finally:
        await proxy.stop()
        await upstream.stop()

    assert len(upstream.range_headers) == 2
    resume = upstream.range_headers[1]
    assert resume is not None
    offset = int(resume.removeprefix("bytes=").split("-")[0])
    # The producer read past the abort point into the buffer before reconnecting
    assert offset >= ABORT_AFTER
