"""
Audio Proxy Server.

HTTP server that proxies audio streams from Qobuz CDN to DLNA devices,
handling URL expiration transparently.
"""

import asyncio
import contextlib
import logging
import socket
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from aiohttp import web, ClientError, ClientSession, ClientTimeout

from .url_provider import StreamingURLProvider

logger = logging.getLogger(__name__)

# URL refresh settings
DEFAULT_URL_MAX_AGE_SECONDS = 240  # Refresh before 5-minute TTL
STREAM_CHUNK_SIZE = 64 * 1024  # 64KB chunks
REQUEST_TIMEOUT_SECONDS = 30
# Per-read timeout: fail fast when the CDN stalls mid-stream instead of hanging
# forever (the overall stream has no total timeout).
READ_TIMEOUT_SECONDS = 30
# Mid-stream reconnect settings: how many times to reconnect (with a Range resume)
# before giving up, and how long to back off between attempts.
MAX_UPSTREAM_RETRIES = 3
UPSTREAM_RETRY_DELAY_SECONDS = 0.5
# Read-ahead buffer: read from the CDN ahead of the renderer so short upstream
# stalls and reconnect pauses never drain the device's playback buffer (the
# likely cause of renderer-initiated skips — see the stream diagnostics below).
DEFAULT_READAHEAD_BUFFER_BYTES = 6 * 1024 * 1024  # 6 MB
# Instrumentation thresholds: a CDN read or a renderer write that blocks longer
# than this is logged. A sub-timeout hiccup (the read timeout is 30 s) is long
# enough to underrun a renderer, yet today it leaves no trace in the logs.
SLOW_UPSTREAM_READ_SECONDS = 2.0
SLOW_CLIENT_WRITE_SECONDS = 2.0
# A short full-body GET that is followed by a new request for the same track
# within this window is a renderer probe (Sonos opens a GET, reads a few
# hundred KB to sniff codec/headers, aborts and re-opens — often with a Range),
# not a genuine mid-stream drop. The drop warning is held back this long so it
# can be downgraded when the follow-up request arrives.
PROBE_FOLLOWUP_WINDOW_SECONDS = 2.0


def _parse_range_start(range_header: str) -> int:
    """Extract the start byte from a Range header ("bytes=X-...")."""
    try:
        return int(range_header.split("=", 1)[1].split("-", 1)[0] or 0)
    except (IndexError, ValueError):
        return 0


@dataclass
class RegisteredTrack:
    """A track registered with the proxy server."""

    track_id: str
    qobuz_url: str
    content_type: str
    url_fetched_at: float = field(default_factory=time.time)

    def is_url_expired(self, max_age: float = DEFAULT_URL_MAX_AGE_SECONDS) -> bool:
        """Check if the URL has expired or is about to expire."""
        age = time.time() - self.url_fetched_at
        return age >= max_age


# Messages flowing from the upstream reader task to the client-facing consumer
# loop through the read-ahead queue. Bytes are chunk payloads; the dataclasses
# below are the control messages.
@dataclass
class _UpstreamHeaders:
    """Upstream response headers, sent before the first chunk."""

    status: int  # 200 or 206
    content_length: Optional[str] = None
    content_range: Optional[str] = None


@dataclass
class _UpstreamFatal:
    """The CDN could not be recovered from; the client stream must end."""

    reason: str
    status: Optional[int] = None  # bad HTTP status, when that was the cause


@dataclass
class _UpstreamDone:
    """The CDN delivered the complete (remaining) body."""


@dataclass
class _PendingDrop:
    """A short full-body GET held back while we check for a probe follow-up."""

    track_id: str
    bytes_sent: int
    expected_bytes: Optional[int]
    elapsed: float
    rate_mbps: float


class AudioProxyServer:
    """
    Local HTTP proxy server for DLNA audio streaming.

    Provides stable local URLs to DLNA devices while handling:
    - Qobuz URL expiration (5-minute TTL)
    - HTTP range requests for seeking
    - Streaming without full buffering

    Usage:
        url_provider = MetadataServiceURLProvider(metadata_service)
        proxy = AudioProxyServer(
            url_provider=url_provider,
            host="0.0.0.0",
            port=7120,
        )
        await proxy.start()

        # Register a track before playback
        proxy_url = proxy.register_track("12345", qobuz_url, "audio/flac")
        # proxy_url = "http://192.168.1.100:7120/audio/12345.flac"

        # Pass proxy_url to DLNA device
    """

    def __init__(
        self,
        url_provider: StreamingURLProvider,
        host: str = "0.0.0.0",
        port: int = 7120,
        url_max_age: float = DEFAULT_URL_MAX_AGE_SECONDS,
        readahead_bytes: int = DEFAULT_READAHEAD_BUFFER_BYTES,
    ):
        """
        Initialize audio proxy server.

        Args:
            url_provider: Provider for fetching fresh streaming URLs
            host: Host to bind to
            port: Port to listen on
            url_max_age: Maximum URL age before refresh (seconds)
            readahead_bytes: How far to read ahead of the renderer from the
                CDN (bytes). Short upstream stalls and reconnect pauses are
                absorbed by this buffer instead of underrunning the device.
        """
        self._url_provider = url_provider
        self._host = host
        self._port = port
        self._url_max_age = url_max_age
        self._readahead_bytes = readahead_bytes

        self._tracks: Dict[str, RegisteredTrack] = {}
        self._on_delivery_failure: Optional[Callable[[str, bool], None]] = None
        # Short full-body GETs held back before logging them as a mid-stream
        # drop: if the renderer re-requests the same track within the probe
        # window (Sonos startup pattern), they are downgraded to debug.
        self._pending_drop_logs: Dict[str, List[_PendingDrop]] = {}
        self._pending_drop_flushers: Dict[str, "asyncio.Task[None]"] = {}
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None

        # Will be set after start() to actual bound address
        self._actual_host: Optional[str] = None

    @property
    def base_url(self) -> str:
        """Get the base URL for this proxy server."""
        host = self._actual_host or self._host
        # Use actual IP if bound to 0.0.0.0
        if host == "0.0.0.0":
            host = self._get_local_ip()
        return f"http://{host}:{self._port}"

    @property
    def is_running(self) -> bool:
        """Check if the server is running."""
        return self._site is not None

    async def start(self) -> None:
        """Start the proxy server."""
        self._app = web.Application()
        self._app.router.add_get("/audio/{track_id}", self._handle_audio)
        self._app.router.add_get("/audio/{track_id}.flac", self._handle_audio)
        self._app.router.add_get("/audio/{track_id}.mp3", self._handle_audio)

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()

        self._site = web.TCPSite(self._runner, self._host, self._port)
        await self._site.start()

        logger.info(f"Audio proxy server started on {self._host}:{self._port}")

    async def stop(self) -> None:
        """Stop the proxy server."""
        if self._site:
            await self._site.stop()
            self._site = None
        if self._runner:
            await self._runner.cleanup()
            self._runner = None

        self._tracks.clear()
        self._pending_drop_logs.clear()
        self._pending_drop_flushers.clear()
        logger.info("Audio proxy server stopped")

    def register_track(
        self,
        track_id: str,
        qobuz_url: str,
        content_type: str = "audio/flac",
        proxy_key: Optional[str] = None,
    ) -> str:
        """
        Register a track for proxying.

        Args:
            track_id: Qobuz track ID
            qobuz_url: Current Qobuz streaming URL
            content_type: MIME type of the audio
            proxy_key: Optional key for the proxy URL path (defaults to track_id).
                       Use a unique key like "{track_id}_{queue_item_id}" to produce
                       distinct proxy URLs for duplicate tracks in a queue.

        Returns:
            Local proxy URL for the track
        """
        key = proxy_key or track_id
        self._tracks[key] = RegisteredTrack(
            track_id=track_id,
            qobuz_url=qobuz_url,
            content_type=content_type,
            url_fetched_at=time.time(),
        )

        # Determine extension from content type
        ext = "flac" if "flac" in content_type else "mp3"
        proxy_url = f"{self.base_url}/audio/{key}.{ext}"

        logger.debug(f"Registered track {track_id} (key={key}) -> {proxy_url}")
        return proxy_url

    def set_delivery_failure_callback(self, callback: Callable[[str, bool], None]) -> None:
        """Register ``callback(proxy_key, before_audio)`` for streams we could not serve.

        ``before_audio`` is True when the renderer got no audio at all (an error
        response), False when the stream was cut short after audio was sent.
        """
        self._on_delivery_failure = callback

    def _report_delivery_failure(self, proxy_key: str, before_audio: bool) -> None:
        if self._on_delivery_failure:
            try:
                self._on_delivery_failure(proxy_key, before_audio)
            except Exception as e:
                logger.error(f"Delivery failure callback error: {e}")

    def unregister_track(self, track_id: str) -> None:
        """Remove a track from the registry."""
        if track_id in self._tracks:
            del self._tracks[track_id]
            logger.debug(f"Unregistered track {track_id}")

    def update_track_url(self, track_id: str, qobuz_url: str) -> None:
        """Update the Qobuz URL for a registered track."""
        if track_id in self._tracks:
            track = self._tracks[track_id]
            track.qobuz_url = qobuz_url
            track.url_fetched_at = time.time()
            logger.debug(f"Updated URL for track {track_id}")

    async def _handle_audio(self, request: web.Request) -> web.StreamResponse:
        """Handle audio stream requests from DLNA devices."""
        # Extract proxy key (remove extension if present). Note: this is the
        # registration key, not necessarily the Qobuz track ID — gapless
        # registers tracks with composite keys like "{track_id}_{queue_item_id}"
        # so duplicates in a queue get distinct proxy URLs.
        proxy_key = request.match_info["track_id"]
        proxy_key = proxy_key.rsplit(".", 1)[0]  # Remove .flac/.mp3

        # Check if track is registered
        track = self._tracks.get(proxy_key)
        if not track:
            logger.warning(f"Unknown track requested: {proxy_key}")
            return web.Response(status=404, text="Track not found")

        # Check if URL needs refresh. force=True bypasses the metadata cache:
        # its TTL is longer than the proxy's max age, so a plain fetch inside
        # the overlap window would hand back the same dying URL while resetting
        # url_fetched_at — making the proxy trust it for another full cycle.
        if track.is_url_expired(self._url_max_age):
            logger.info(f"Refreshing expired URL for track {track.track_id}")
            if not await self._refresh_track_url(track, force=True):
                if request.method != "HEAD":
                    self._report_delivery_failure(proxy_key, True)
                return web.Response(status=502, text="Failed to refresh streaming URL")

        # HEAD probes (Denon/HEOS send one before every GET) route here too via
        # add_get's implicit HEAD support. Answer them headers-only — streaming
        # the body just to have aiohttp discard it downloads the whole track
        # from the CDN.
        if request.method == "HEAD":
            return await self._handle_head_probe(track)

        # Forward request to Qobuz CDN
        return await self._proxy_stream(request, track, proxy_key)

    async def _handle_head_probe(self, track: RegisteredTrack) -> web.Response:
        """Answer a HEAD probe from upstream headers, without a body transfer."""
        response = web.Response(
            status=200,
            headers={"Content-Type": track.content_type, "Accept-Ranges": "bytes"},
        )
        timeout = ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
        try:
            async with ClientSession(timeout=timeout) as session:
                async with session.head(track.qobuz_url, allow_redirects=True) as upstream:
                    cl = upstream.headers.get("Content-Length")
                    # Only a 200 carries the whole file's size; a 206's length
                    # is just the range the CDN chose to send.
                    if upstream.status == 200 and cl and cl.isdigit():
                        # Via the header: the content_length property raises on a
                        # body-less Response, so the size was silently dropped.
                        response.headers["Content-Length"] = cl
        except Exception as e:
            # A probe answer without Content-Length is still useful; renderers
            # mostly check availability and type here.
            logger.debug(f"Upstream HEAD failed for track {track.track_id}: {e}")
        return response

    async def _proxy_stream(
        self,
        request: web.Request,
        track: RegisteredTrack,
        proxy_key: str,
    ) -> web.StreamResponse:
        """Proxy the audio stream from Qobuz CDN.

        The CDN is read by a background task into a bounded read-ahead buffer
        (``self._readahead_bytes``); the client is fed from that buffer. This
        decouples the two legs: short upstream stalls and reconnect pauses are
        absorbed by the buffer instead of underrunning the renderer's playback
        buffer (the suspected cause of renderer-initiated track skips). If the
        upstream connection dies mid-stream (the CDN occasionally aborts
        long-running transfers with a short read), the reader reconnects with
        a Range request from the last byte *read* — the client never notices,
        because the buffer keeps supplying audio while it reconnects.
        """
        # A new request for this track resolves any pending "dropped
        # mid-stream" warning: a quick re-request is the renderer's probe /
        # startup pattern, not a genuine drop.
        self._note_followup_request(proxy_key)

        # Build headers for upstream request
        headers: Dict[str, str] = {}

        # Forward Range header for seeking support
        range_header = request.headers.get("Range")
        request_start = 0
        if range_header:
            headers["Range"] = range_header
            request_start = _parse_range_start(range_header)
            logger.debug(f"Proxying with Range: {range_header}")

        max_items = max(1, self._readahead_bytes // STREAM_CHUNK_SIZE)
        queue: asyncio.Queue = asyncio.Queue(maxsize=max_items)
        producer = asyncio.create_task(
            self._upstream_reader(track, proxy_key, headers, request_start, queue)
        )

        response: Optional[web.StreamResponse] = None
        expected_bytes: Optional[int] = None
        is_range = range_header is not None
        stream_start = time.monotonic()
        bytes_sent = 0

        try:
            while True:
                msg = await queue.get()

                if isinstance(msg, _UpstreamHeaders):
                    status = 206 if msg.status == 206 else 200
                    response_headers: Dict[str, str] = {
                        "Content-Type": track.content_type,
                        "Accept-Ranges": "bytes",
                    }
                    if msg.content_length is not None:
                        response_headers["Content-Length"] = msg.content_length
                        expected_bytes = (
                            int(msg.content_length) if msg.content_length.isdigit() else None
                        )
                    if msg.content_range is not None:
                        response_headers["Content-Range"] = msg.content_range

                    logger.debug(f"Streaming track {track.track_id}, headers: {response_headers}")
                    response = web.StreamResponse(
                        status=status,
                        headers=response_headers,
                    )
                    try:
                        await response.prepare(request)
                    except (ConnectionResetError, ConnectionError):
                        logger.debug(
                            f"Client connection closed for track {track.track_id} "
                            "before headers were sent"
                        )
                        return web.Response(status=499, text="Client closed connection")
                    continue

                if isinstance(msg, _UpstreamFatal):
                    logger.error(f"Upstream failed for track {track.track_id}: {msg.reason}")
                    self._report_delivery_failure(proxy_key, response is None)
                    if response is None:
                        return web.Response(
                            status=502,
                            text=f"Upstream error: {msg.reason}",
                        )
                    # Headers already sent — nothing more we can do
                    self._log_stream_end(
                        track=track,
                        proxy_key=proxy_key,
                        bytes_sent=bytes_sent,
                        expected_bytes=expected_bytes,
                        elapsed=time.monotonic() - stream_start,
                        is_range=is_range,
                        completed=False,
                    )
                    return response

                if isinstance(msg, _UpstreamDone):
                    if response is None:  # defensive: headers always come first
                        return web.Response(status=502, text="Upstream error: no response headers")
                    await response.write_eof()
                    self._log_stream_end(
                        track=track,
                        proxy_key=proxy_key,
                        bytes_sent=bytes_sent,
                        expected_bytes=expected_bytes,
                        elapsed=time.monotonic() - stream_start,
                        is_range=is_range,
                        completed=True,
                    )
                    return response

                # A chunk payload: write it to the client
                if response is None:  # defensive: headers always precede chunks
                    return web.Response(
                        status=502, text="Proxy error: stream started without headers"
                    )
                write_start = time.monotonic()
                try:
                    await response.write(msg)
                except (ConnectionResetError, ConnectionError):
                    # Client disconnected - this is normal when Sonos probes or seeks
                    logger.debug(f"Client connection closed for track {track.track_id}")
                    self._log_stream_end(
                        track=track,
                        proxy_key=proxy_key,
                        bytes_sent=bytes_sent,
                        expected_bytes=expected_bytes,
                        elapsed=time.monotonic() - stream_start,
                        is_range=is_range,
                        completed=False,
                    )
                    return response
                write_stall = time.monotonic() - write_start
                if write_stall >= SLOW_CLIENT_WRITE_SECONDS:
                    logger.warning(
                        "Renderer slow to consume track %s: write blocked for %.1fs "
                        "(%d bytes buffered ahead). Suspect renderer-side network "
                        "or decode bottleneck.",
                        track.track_id,
                        write_stall,
                        queue.qsize() * STREAM_CHUNK_SIZE,
                    )
                bytes_sent += len(msg)
        except asyncio.CancelledError:
            logger.debug(f"Stream cancelled for track {track.track_id}")
            raise
        except Exception as e:
            logger.error(f"Proxy error for track {track.track_id}: {type(e).__name__}: {e}")
            logger.debug(f"Full traceback: {traceback.format_exc()}")
            self._report_delivery_failure(proxy_key, response is None)
            if response is not None:
                return response
            return web.Response(status=502, text=f"Proxy error: {e}")
        finally:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer

    async def _upstream_reader(
        self,
        track: RegisteredTrack,
        proxy_key: str,
        base_headers: Dict[str, str],
        start_offset: int,
        queue: "asyncio.Queue",
    ) -> None:
        """Read from the CDN into the read-ahead queue, self-healing on failure.

        Runs as a background task next to the client-facing consumer loop in
        ``_proxy_stream``. Reads as fast as the buffer allows and reconnects
        with a Range resume from the last byte read, so brief CDN failures
        never reach the client. Control messages (``_UpstreamHeaders``,
        ``_UpstreamFatal``, ``_UpstreamDone``) and chunk bytes are enqueued in
        order; this task never raises.
        """
        offset = start_offset  # absolute byte position of the next upstream byte
        headers_enqueued = False
        retries = 0
        expired_url_retry_done = False
        # No total timeout, but a per-read timeout so a stalled CDN connection
        # fails fast instead of hanging forever.
        timeout = ClientTimeout(total=None, connect=30, sock_read=READ_TIMEOUT_SECONDS)

        while True:
            upstream_headers = dict(base_headers)
            if offset > start_offset:
                upstream_headers["Range"] = f"bytes={offset}-"

            try:
                logger.debug(
                    f"Connecting to upstream URL for track {track.track_id}: "
                    f"{track.qobuz_url[:100]}..."
                )
                async with ClientSession(timeout=timeout) as session:
                    async with session.get(
                        track.qobuz_url,
                        headers=upstream_headers,
                    ) as upstream_response:
                        if upstream_response.status not in (200, 206):
                            # An expired signed URL surfaces as an error *status*
                            # (401/403/410), not an exception — refresh and retry
                            # once before failing the renderer's request.
                            if (
                                not headers_enqueued
                                and not expired_url_retry_done
                                and upstream_response.status in (401, 403, 410)
                            ):
                                expired_url_retry_done = True
                                logger.info(
                                    f"Upstream {upstream_response.status} for track "
                                    f"{track.track_id} — URL likely expired; fetching "
                                    "a fresh URL and retrying"
                                )
                                if await self._refresh_track_url(track, force=True):
                                    continue
                            logger.warning(
                                f"Upstream error for track {track.track_id}: "
                                f"{upstream_response.status}"
                            )
                            await queue.put(
                                _UpstreamFatal(
                                    reason=f"upstream status {upstream_response.status}",
                                    status=upstream_response.status,
                                )
                            )
                            return

                        if offset > start_offset and upstream_response.status != 206:
                            # Upstream ignored our resume Range; restarting from
                            # byte 0 would corrupt the audio stream
                            logger.error(
                                f"Upstream ignored resume Range for track {track.track_id}; "
                                "aborting stream"
                            )
                            await queue.put(
                                _UpstreamFatal(reason="upstream ignored resume Range request")
                            )
                            return

                        if not headers_enqueued:
                            headers_enqueued = True
                            await queue.put(
                                _UpstreamHeaders(
                                    status=upstream_response.status,
                                    content_length=upstream_response.headers.get("Content-Length"),
                                    content_range=upstream_response.headers.get("Content-Range"),
                                )
                            )

                        chunks = upstream_response.content.iter_chunked(STREAM_CHUNK_SIZE)
                        while True:
                            read_start = time.monotonic()
                            chunk = await chunks.__anext__()
                            read_stall = time.monotonic() - read_start
                            if read_stall >= SLOW_UPSTREAM_READ_SECONDS:
                                logger.warning(
                                    "Upstream stall for track %s: CDN sent no data for "
                                    "%.1fs (offset %d, %d bytes buffered ahead). The "
                                    "read-ahead buffer absorbs this; frequent stalls "
                                    "point at the CDN leg.",
                                    track.track_id,
                                    read_stall,
                                    offset,
                                    queue.qsize() * STREAM_CHUNK_SIZE,
                                )
                            offset += len(chunk)
                            await queue.put(chunk)

            except asyncio.CancelledError:
                raise
            except StopAsyncIteration:
                await queue.put(_UpstreamDone())
                return
            except (ClientError, asyncio.TimeoutError) as e:
                # Upstream-side failure — retry with a Range resume
                retries += 1
                if retries > MAX_UPSTREAM_RETRIES:
                    logger.error(
                        f"Upstream failed for track {track.track_id} after "
                        f"{MAX_UPSTREAM_RETRIES} retries: {type(e).__name__}: {e}"
                    )
                    await queue.put(_UpstreamFatal(reason=f"{type(e).__name__}: {e}"))
                    return
                logger.warning(
                    f"Upstream connection lost for track {track.track_id} at "
                    f"offset {offset} ({type(e).__name__}: {e}); "
                    f"reconnecting ({retries}/{MAX_UPSTREAM_RETRIES})"
                )
                await asyncio.sleep(UPSTREAM_RETRY_DELAY_SECONDS * retries)
                await self._refresh_track_url(track, force=True)
            except Exception as e:
                logger.error(
                    f"Upstream reader error for track {track.track_id}: {type(e).__name__}: {e}"
                )
                logger.debug(f"Full traceback: {traceback.format_exc()}")
                await queue.put(_UpstreamFatal(reason=f"{type(e).__name__}: {e}"))
                return

    async def _refresh_track_url(self, track: RegisteredTrack, force: bool = False) -> bool:
        """Fetch a fresh streaming URL before retrying (signed URLs can go stale).

        force=True bypasses the URL provider's cache — required whenever the
        current URL is known or suspected dead, since a cached "valid" URL may
        be the very one that just failed.

        Returns:
            True if a fresh URL was applied, False if the refresh failed.
        """
        try:
            fresh_url = await self._url_provider.get_streaming_url(track.track_id, force=force)
            track.qobuz_url = fresh_url
            track.url_fetched_at = time.time()
            return True
        except Exception as e:
            logger.warning(
                f"Could not refresh URL for track {track.track_id}: {e}; retrying with old URL"
            )
            return False

    def _log_stream_end(
        self,
        track: RegisteredTrack,
        proxy_key: str,
        bytes_sent: int,
        expected_bytes: Optional[int],
        elapsed: float,
        is_range: bool,
        completed: bool,
    ) -> None:
        """Log the outcome of a proxied stream with throughput diagnostics.

        Distinguishes a genuine mid-stream drop (renderer gave up or its buffer
        underran) from benign disconnects (a Sonos probe, a seek, or a finished
        transfer). Average throughput is included so we can tell *which*: a low
        Mbit/s well under the stream bitrate points at the proxy/network not
        keeping the device's buffer full; a high rate that simply stops points
        at the renderer being unable to sustain decode/output at this quality.

        A short full-body GET could be either a genuine drop or a probe (Sonos
        aborts its startup GET and re-opens immediately). The warning is held
        back for ``PROBE_FOLLOWUP_WINDOW_SECONDS`` and downgraded to debug when
        a follow-up request for the same track arrives — see
        ``_note_followup_request``.
        """
        rate_mbps = (bytes_sent * 8 / elapsed / 1_000_000) if elapsed > 0 else 0.0
        pct = f"{bytes_sent / expected_bytes * 100:.1f}%" if expected_bytes else "?"

        # A mid-transfer drop: a full-body request (not a range/seek) that ended
        # well short of the advertised length. This is the stutter/stop symptom.
        short = expected_bytes is not None and bytes_sent < expected_bytes * 0.95
        if not completed and short and not is_range:
            self._defer_drop_warning(
                proxy_key,
                _PendingDrop(
                    track_id=track.track_id,
                    bytes_sent=bytes_sent,
                    expected_bytes=expected_bytes,
                    elapsed=elapsed,
                    rate_mbps=rate_mbps,
                ),
            )
        elif completed:
            logger.debug(
                "Finished streaming track %s: %d bytes in %.1fs (%.2f Mbit/s avg)",
                track.track_id,
                bytes_sent,
                elapsed,
                rate_mbps,
            )
        else:
            logger.debug(
                "Client disconnected after %d bytes (%s) for track %s "
                "(range=%s, %.1fs, %.2f Mbit/s avg)",
                bytes_sent,
                pct,
                track.track_id,
                is_range,
                elapsed,
                rate_mbps,
            )

    def _defer_drop_warning(self, proxy_key: str, record: _PendingDrop) -> None:
        """Hold back a "dropped mid-stream" warning for the probe window.

        If the renderer re-requests the same track within the window (the Sonos
        startup pattern: open, sniff, abort, re-open), the pending records are
        downgraded to debug instead of logged as warnings.
        """
        self._pending_drop_logs.setdefault(proxy_key, []).append(record)
        if proxy_key not in self._pending_drop_flushers:
            self._pending_drop_flushers[proxy_key] = asyncio.ensure_future(
                self._flush_pending_drops_later(proxy_key)
            )

    def _note_followup_request(self, proxy_key: str) -> None:
        """A new request for this track arrived: resolve pending drop warnings.

        Called synchronously at the start of ``_proxy_stream``, before any
        await, so it cannot race the flusher waking up.
        """
        records = self._pending_drop_logs.pop(proxy_key, None)
        if not records:
            return
        flusher = self._pending_drop_flushers.pop(proxy_key, None)
        if flusher is not None:
            flusher.cancel()
        for record in records:
            pct = (
                f"{record.bytes_sent / record.expected_bytes * 100:.1f}%"
                if record.expected_bytes
                else "?"
            )
            logger.debug(
                "Client dropped track %s after %d/%d bytes (%s) in %.1fs "
                "(%.2f Mbit/s avg) but re-requested it within %.1fs — probe "
                "pattern, not a mid-stream drop",
                record.track_id,
                record.bytes_sent,
                record.expected_bytes,
                pct,
                record.elapsed,
                record.rate_mbps,
                PROBE_FOLLOWUP_WINDOW_SECONDS,
            )

    async def _flush_pending_drops_later(self, proxy_key: str) -> None:
        """Log held-back drop warnings once the probe window has passed."""
        try:
            await asyncio.sleep(PROBE_FOLLOWUP_WINDOW_SECONDS)
        finally:
            self._pending_drop_flushers.pop(proxy_key, None)
        records = self._pending_drop_logs.pop(proxy_key, [])
        for record in records:
            pct = (
                f"{record.bytes_sent / record.expected_bytes * 100:.1f}%"
                if record.expected_bytes
                else "?"
            )
            logger.warning(
                "Renderer dropped track %s mid-stream: sent %d/%d bytes (%s) in "
                "%.1fs (%.2f Mbit/s avg). Suspect buffer underrun or renderer "
                "cannot sustain this quality.",
                record.track_id,
                record.bytes_sent,
                record.expected_bytes,
                pct,
                record.elapsed,
                record.rate_mbps,
            )

    def _get_local_ip(self) -> str:
        """Get local IP address for proxy URL."""
        try:
            # Connect to external address to determine local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"
