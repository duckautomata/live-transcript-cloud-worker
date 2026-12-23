"""Per-stream chunk pipeline: transcribe -> submit line -> hand off media.

Ordering rules (docs/01, docs/06):

- Line IDs are a strict gapless sequence assigned from local state.
- Nothing is sent before one chunk of the stream was transcribed. The first
  line makes the stream this worker's until it ends, so empty lines from a
  provider that is down would keep a backup worker from taking it.
- At most one in-flight POST /line per channel, submission is serialised.
- A 409 means the server disagrees; the only recovery is a full /sync.
- Media for line N is enqueued only after /line N returned. Media for a line
  that did not land is parked and released to the uploader as soon as a later
  /line or /sync shows the server holds the line. After the stream's last
  line there is no later /line, so a pipeline that ends with the server
  behind sends one final /sync.

Transcription requests, by contrast, are pure and can overlap. The pipeline
keeps up to ``transcription.concurrency`` provider calls in flight and
awaits them strictly in chunk order, so a provider hiccup on chunk N never
reorders lines, it just delays N+1's already-started request from being
consumed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from dataclasses import replace

from .audio import pcm_to_wav
from .config import Config, StreamerConfig
from .models import Chunk, Line, MediaType, Segment
from .server_client import LineResult
from .state import ChannelState
from .transcribe import TranscriptionService
from .uploader import MediaUploader

logger = logging.getLogger(__name__)

CHUNK_QUEUE_SIZE = 32
QUEUE_WARN_DEPTH = 10
LINE_LATENCY_WARN_SECONDS = 20.0

# Chunks in a row that could not be transcribed, with no line sent yet, before
# the server is told this worker cannot start the stream.
FAILURES_TO_GIVE_UP = 3

_END = None  # queue sentinel


class StreamPipeline:
    """Consumes one stream's chunks. Created per capture session."""

    def __init__(
        self,
        config: Config,
        streamer: StreamerConfig,
        state: ChannelState,
        server,
        transcriber: TranscriptionService,
        uploader: MediaUploader,
    ) -> None:
        self.config = config
        self.streamer = streamer
        self.state = state
        self.server = server
        self.transcriber = transcriber
        self.uploader = uploader
        self.queue: asyncio.Queue[Chunk | None] = asyncio.Queue(maxsize=CHUNK_QUEUE_SIZE)
        # True while the server may lack some of this stream's lines: a /line
        # that never landed, or a 409 whose /sync failed. Media parked by an
        # earlier run of the same stream (a capture or worker restart) counts
        # too, since its lines may still be missing.
        self._server_behind = bool(state.parked_media(state.stream_id))
        # Chunks held back until one is transcribed, None once that is over.
        # A stream that already has lines went through it before.
        self._held: list[tuple[Chunk, list[Segment]]] | None = None if state.transcript else []
        # The server holds a line of this stream from us: it is ours for good.
        self.landed = bool(state.transcript)
        # The stream is not ours: the server says so, or it cannot be started
        # here. Nothing more is sent.
        self.refused = False

    async def emit(self, chunk: Chunk) -> None:
        """Capture-side entry point; blocks when the queue is full so
        capture backpressure is explicit (docs/07: every queue is bounded)."""
        depth = self.queue.qsize()
        if depth >= QUEUE_WARN_DEPTH:
            logger.warning(
                "[%s] transcription backlog: %d chunks (~%.0fs of audio)",
                self.streamer.key,
                depth,
                depth * self.config.server.buffer_size_seconds,
            )
        await self.queue.put(chunk)

    async def finish(self) -> None:
        await self.queue.put(_END)

    async def run(self) -> None:
        """Drain the queue until the end sentinel, submitting lines in order."""
        window: asyncio.Queue[tuple[Chunk, asyncio.Task] | None] = asyncio.Queue(maxsize=max(1, self.config.transcription.concurrency))

        async def feeder() -> None:
            while True:
                chunk = await self.queue.get()
                if chunk is _END:
                    await window.put(None)
                    return
                task = asyncio.create_task(self._transcribe(chunk))
                try:
                    await window.put((chunk, task))
                except asyncio.CancelledError:
                    # Cancelled mid-handoff: the pair never reached the
                    # window, so nothing else can clean it up.
                    task.cancel()
                    chunk.path.unlink(missing_ok=True)
                    raise

        feeder_task = asyncio.create_task(feeder())
        try:
            while True:
                item = await window.get()
                if item is None:
                    break
                chunk, task = item
                try:
                    segments = await task
                    await self._deliver(chunk, segments)
                except asyncio.CancelledError:
                    task.cancel()
                    chunk.path.unlink(missing_ok=True)
                    raise
                except Exception:
                    # An escaped exception here must never kill the consumer:
                    # capture blocks on emit() when the queue fills, so a dead
                    # consumer wedges the whole channel. Drop the chunk, keep
                    # consuming, and be loud about it.
                    logger.exception(
                        "[%s] pipeline error on chunk at %d; dropping chunk and continuing",
                        chunk.key,
                        int(chunk.audio_start_time),
                    )
                    task.cancel()
                    chunk.path.unlink(missing_ok=True)
        finally:
            feeder_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await feeder_task
            # Never leak transcription tasks or chunk files on cancellation.
            while not window.empty():
                leftover = window.get_nowait()
                if leftover is not None:
                    leftover[1].cancel()
                    leftover[0].path.unlink(missing_ok=True)
            while not self.queue.empty():
                stranded = self.queue.get_nowait()
                if stranded is not None:
                    stranded.path.unlink(missing_ok=True)
            for chunk, _ in self._held or []:
                chunk.path.unlink(missing_ok=True)
        # Only after a normal end: a cancelled pipeline skips this, and its
        # parked media waits on disk for the stream's next line. Contained
        # like _submit: an escape would skip the watcher's deactivate.
        try:
            await self._final_resync()
        except Exception:
            logger.exception("[%s] final resync failed unexpectedly", self.streamer.key)

    async def _final_resync(self) -> None:
        """Repair the server's copy once more if the last lines never landed.

        Repairs normally ride on the next line's 409, but the stream's last
        line has no next line: without this the server would keep the gap,
        and the media parked for those lines would be discarded when the next
        stream starts.
        """
        if not self._server_behind or not self.state.transcript or self.refused:
            return
        logger.warning(
            "[%s] capture ended with the server missing lines; resyncing full state (%d lines)",
            self.streamer.key,
            len(self.state.transcript),
        )
        through = self.state.next_line_id - 1
        if await self.server.sync(self.streamer.key, self.state.sync_payload()):
            self._server_behind = False
            self._release_parked(through)
            return
        parked = len(self.state.parked_media(self.state.stream_id))
        logger.error(
            "[%s] final resync failed; the server stays behind until this stream's next line lands%s",
            self.streamer.key,
            f" ({parked} parked media file(s) wait for it)" if parked else "",
        )

    def _release_parked(self, through_line_id: int) -> None:
        """Hand parked media of lines the server now holds to the uploader."""
        released = self.state.release_parked_media(self.state.stream_id, through_line_id)
        if not released:
            return
        logger.info(
            "[%s] lines %d-%d reached the server; uploading their %d parked media file(s)",
            self.streamer.key,
            released[0].line_id,
            released[-1].line_id,
            len(released),
        )
        for media in released:
            self.uploader.enqueue(self.streamer.key, media.stream_id, media.line_id, media.path)

    async def _transcribe(self, chunk: Chunk) -> list[Segment] | None:
        """The chunk's segments, empty for silence; None when it could not be
        transcribed."""
        started = time.monotonic()
        relative = await self.transcriber.transcribe(pcm_to_wav(chunk.pcm))
        elapsed = time.monotonic() - started
        if relative is None:
            logger.error(
                "[%s] chunk at %d could not be transcribed by any provider",
                chunk.key,
                int(chunk.audio_start_time),
            )
            return None
        logger.debug(
            "[%s] transcribed %.1fs chunk in %.2fs (%d segments)",
            chunk.key,
            chunk.duration,
            elapsed,
            len(relative),
        )
        segments = []
        for rel_start, text in relative:
            text = text.strip()
            if text:
                segments.append(Segment(timestamp=math.floor(chunk.audio_start_time + rel_start), text=text))
        return segments

    async def _deliver(self, chunk: Chunk, segments: list[Segment] | None) -> None:
        """Submit a chunk's line, or hold it back while nothing of the stream
        has been transcribed yet. A chunk that failed is an empty line.

        A worker that cannot start the stream gives it up. The one exception is
        a transcription service that is down while no other worker can take the
        stream: the server then leaves it here for a while, in case the service
        comes back."""
        if self.refused:
            chunk.path.unlink(missing_ok=True)
            return
        if self._held is None:
            await self._submit(chunk, segments or [])
            return
        self._held.append((replace(chunk, pcm=b""), segments or []))
        if segments is None:
            if len(self._held) < FAILURES_TO_GIVE_UP:
                return
            reason, temporary = self.transcriber.last_error, self.transcriber.last_error_temporary
            logger.error("[%s] cannot start %s: %s", chunk.key, chunk.stream_id, reason)
            ours = await self.server.start_failed(self.streamer.key, f"transcription is failing: {reason}", temporary)
            if ours and temporary:
                return
            if ours is not None:
                self.refused = True
                for held_chunk, _ in self._held:
                    held_chunk.path.unlink(missing_ok=True)
                self._held = []
                return
        held, self._held = self._held, None
        for held_chunk, held_segments in held:
            if self.refused:
                held_chunk.path.unlink(missing_ok=True)
                continue
            await self._submit(held_chunk, held_segments)

    async def _submit(self, chunk: Chunk, segments: list[Segment]) -> None:
        """Append locally, POST, recover from 409 via full /sync, then hand
        the chunk file to the media queue (or delete it)."""
        line = Line(
            id=self.state.next_line_id,
            timestamp=math.floor(chunk.audio_start_time),
            segments=tuple(segments),
            vod_accurate=chunk.vod_accurate,
        )
        # Local state first: the /sync payload must already include this
        # line when a 409 comes back (docs/02).
        self.state.append_line(line)

        started = time.monotonic()
        result = await self.server.post_line(self.streamer.key, chunk.stream_id, line)
        delivered = result is LineResult.OK
        if result is LineResult.CONFLICT:
            logger.warning(
                "[%s] line %d conflicted; resyncing full state (%d lines)",
                chunk.key,
                line.id,
                len(self.state.transcript),
            )
            delivered = await self.server.sync(self.streamer.key, self.state.sync_payload())
            if not delivered:
                logger.error("[%s] resync failed; server remains behind until next success", chunk.key)
        elif result is LineResult.FAILED:
            logger.warning(
                "[%s] line %d not delivered; kept locally, a later 409->sync will repair",
                chunk.key,
                line.id,
            )
        if result is LineResult.REFUSED:
            logger.warning("[%s] stream %s is another worker's; stopping its capture", chunk.key, chunk.stream_id)
            self.refused = True
            chunk.path.unlink(missing_ok=True)
            return
        self._server_behind = not delivered
        self.landed = self.landed or delivered

        if chunk.lag_from is not None:
            # A stamp from the stream's clock (see Chunk.lag_from): measure the
            # backlog from when the capture produced the chunk instead.
            latency = time.time() - chunk.lag_from
            measured_from = "since capture"
        else:
            latency = time.time() - (chunk.audio_start_time + chunk.duration)
            measured_from = "behind the audio edge"
        post_ms = (time.monotonic() - started) * 1000
        log = logger.warning if latency > LINE_LATENCY_WARN_SECONDS else logger.debug
        log(
            "[%s] line %d posted in %.0fms, %.1fs %s",
            chunk.key,
            line.id,
            post_ms,
            latency,
            measured_from,
        )

        same_stream = chunk.stream_id == self.state.stream_id
        if delivered and same_stream:
            # The server now holds every line up to this one: /line is only
            # accepted as the next ID after the server's last, and a /sync
            # carries the whole transcript. Released before this line's own
            # media so uploads stay in line order.
            self._release_parked(line.id)

        wants_media = chunk.media_type is not MediaType.NONE and same_stream
        if not wants_media:
            chunk.path.unlink(missing_ok=True)
            return
        if not delivered:
            # Media for line N may only be uploaded after /line N landed
            # (docs/06 invariant 4); uploading it earlier costs the server an
            # ffmpeg run and storage writes, then a rejection. Parked durably
            # until a later /line or /sync shows the server holds the line.
            try:
                self.state.park_media(chunk.stream_id, line.id, chunk.path)
            except OSError as exc:
                logger.warning("[%s] could not park media for line %d: %s", chunk.key, line.id, exc)
            else:
                logger.info("[%s] parking media for undelivered line %d until the server holds it", chunk.key, line.id)
            return
        try:
            queued = self.state.enqueue_media(chunk.stream_id, line.id, chunk.path)
        except OSError as exc:
            logger.warning("[%s] could not queue media for line %d: %s", chunk.key, line.id, exc)
            return
        self.uploader.enqueue(self.streamer.key, chunk.stream_id, line.id, queued)
