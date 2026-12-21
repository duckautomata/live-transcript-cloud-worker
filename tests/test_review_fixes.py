"""Regression tests for the confirmed review findings."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from conftest import make_config
from test_pipeline import FakeServer, build, make_chunk, run_pipeline
from test_server_client import Script

from live_transcript_cloud_worker import server_client as sc
from live_transcript_cloud_worker import transcribe as tr
from live_transcript_cloud_worker.config import TranscriptionConfig
from live_transcript_cloud_worker.models import MediaType
from live_transcript_cloud_worker.pipeline import StreamPipeline
from live_transcript_cloud_worker.server_client import (
    LineResult,
    MediaResult,
    ServerClient,
)
from live_transcript_cloud_worker.state import ChannelState
from live_transcript_cloud_worker.transcribe import TranscriptionService
from live_transcript_cloud_worker.uploader import MediaUploader


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(sc, "_backoff", lambda *a, **k: 0.0)
    monkeypatch.setattr(tr, "BACKOFF_BASE", 0.0)
    monkeypatch.setattr(tr, "BACKOFF_CAP", 0.0)


# --- finding: media must not dispatch when the line never landed ------------


async def test_failed_line_parks_media_without_dispatch(tmp_path):
    server = FakeServer()
    server.line_results = [LineResult.FAILED]
    server.sync_ok = False  # the server stays unreachable, final resync included
    pipeline, state, server, uploader = build(tmp_path, server=server)
    chunk = make_chunk(tmp_path, 0)
    await run_pipeline(pipeline, [chunk])
    assert uploader.enqueued == []
    # The undelivered line's file is parked durably, not deleted...
    assert [(p.stream_id, p.line_id) for p in state.parked_media()] == [("abc", 0)]
    assert state.parked_media()[0].path.exists()
    # ...and out of the upload queue, so a boot rescan cannot upload it
    # before the server holds the line.
    assert state.pending_media() == []


async def test_conflict_with_failed_sync_parks_media(tmp_path):
    server = FakeServer()
    server.line_results = [LineResult.CONFLICT]
    server.sync_ok = False
    pipeline, state, _, uploader = build(tmp_path, server=server)
    await run_pipeline(pipeline, [make_chunk(tmp_path, 0)])
    assert uploader.enqueued == []
    assert len(state.parked_media()) == 1
    assert state.pending_media() == []


# --- finding 30: parked media is uploaded once the server holds its line ----


class ModelServer:
    """The live server's line contract: /line is accepted only as the next ID
    (else 409), /sync replaces the stream's transcript. ``down`` makes every
    call fail as if unreachable; ``lose_next_response`` commits the next line
    but reports it failed, like a response lost after the commit."""

    def __init__(self):
        self.held: dict[str, list[int]] = {}
        self.down = False
        self.lose_next_response = False
        self.syncs = 0

    async def post_line(self, channel, stream_id, line):
        if self.down:
            return LineResult.FAILED
        held = self.held.setdefault(stream_id, [])
        if line.id != len(held):
            return LineResult.CONFLICT
        held.append(line.id)
        if self.lose_next_response:
            self.lose_next_response = False
            return LineResult.FAILED
        return LineResult.OK

    async def sync(self, channel, payload):
        self.syncs += 1
        if self.down:
            return False
        self.held[payload["streamId"]] = [rec["id"] for rec in payload["transcript"]]
        return True


class CheckingUploader:
    """Flags media handed over before the server holds its line (the server
    would run ffmpeg and upload, then reject it). Flagged rather than
    asserted, because the pipeline contains exceptions raised from here: a
    flagged entry fails the tests' exact comparisons of ``enqueued``."""

    def __init__(self, server: ModelServer):
        self.server = server
        self.enqueued: list[tuple] = []

    def enqueue(self, key, stream_id, line_id, path):
        if line_id in self.server.held.get(stream_id, []) and path.exists():
            self.enqueued.append((stream_id, line_id))
        else:
            self.enqueued.append(("before the server held it", stream_id, line_id))


def build_model(tmp_path):
    server = ModelServer()
    pipeline, state, _, _ = build(tmp_path, server=server)
    uploader = CheckingUploader(server)
    pipeline.uploader = uploader
    return pipeline, state, server, uploader


async def emit_all(pipeline, chunks):
    for chunk in chunks:
        await pipeline.emit(chunk)
        # The pipeline moves or deletes the chunk file once its line is
        # handled: wait for that before the test changes the server's state.
        async with asyncio.timeout(5):
            while chunk.path.exists():
                await asyncio.sleep(0.005)


async def test_media_parked_during_an_outage_uploads_after_the_409_sync(tmp_path):
    """The review's scenario: lines fail during a blip, the next line's 409
    and /sync repair the transcript, and the parked media must follow it
    instead of waiting for a reboot or being purged by the next stream."""
    pipeline, state, server, uploader = build_model(tmp_path)
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(2)])
    server.down = True
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(2, 5)])
    assert [p.line_id for p in state.parked_media()] == [2, 3, 4]
    server.down = False
    await emit_all(pipeline, [make_chunk(tmp_path, 5)])
    await pipeline.finish()
    await task

    assert server.held["abc"] == [0, 1, 2, 3, 4, 5]
    assert server.syncs == 1  # the 409 repair; nothing left for a final resync
    # Released in line order, before line 5's own media.
    assert uploader.enqueued == [("abc", i) for i in range(6)]
    assert state.parked_media() == []
    # Every file is in the upload queue (the fake uploader keeps them), so a
    # restart would still upload them.
    assert [p.line_id for p in state.pending_media()] == list(range(6))

    # The next stream starting must not throw away what is still queued.
    state.start_new_stream("def", "T2", 2000, MediaType.AUDIO)
    assert [p.line_id for p in state.pending_media()] == list(range(6))


async def test_media_of_a_line_whose_response_was_lost_uploads_after_the_next_line(tmp_path):
    """The server committed line 1 but the worker never heard back: line 2's
    plain 200 proves the server holds line 1, no 409 needed."""
    pipeline, state, server, uploader = build_model(tmp_path)
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, 0)])
    server.lose_next_response = True
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(1, 3)])
    await pipeline.finish()
    await task

    assert server.syncs == 0
    assert uploader.enqueued == [("abc", 0), ("abc", 1), ("abc", 2)]
    assert state.parked_media() == []


async def test_final_resync_repairs_lines_that_failed_at_the_end_of_the_stream(tmp_path):
    """No line follows the stream's last one, so no 409 would ever repair a
    failure there: the pipeline resyncs once when it ends."""
    pipeline, state, server, uploader = build_model(tmp_path)
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, 0)])
    server.down = True
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(1, 3)])
    server.down = False
    await pipeline.finish()
    await task

    assert server.syncs == 1
    assert server.held["abc"] == [0, 1, 2]
    assert uploader.enqueued == [("abc", 0), ("abc", 1), ("abc", 2)]
    assert state.parked_media() == []


async def test_final_resync_also_repairs_a_transcript_without_media(tmp_path):
    server = FakeServer()
    server.line_results = [LineResult.OK, LineResult.FAILED]
    pipeline, state, server, uploader = build(tmp_path, media_type=MediaType.NONE, server=server)
    chunks = [make_chunk(tmp_path, i, media_type=MediaType.NONE) for i in range(2)]
    await run_pipeline(pipeline, chunks)
    assert [[rec["id"] for rec in payload["transcript"]] for payload in server.syncs] == [[0, 1]]
    assert uploader.enqueued == []
    assert state.parked_media() == []


async def test_failed_final_resync_keeps_media_parked(tmp_path, caplog):
    pipeline, state, server, uploader = build_model(tmp_path)
    server.down = True
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(2)])
    await pipeline.finish()
    await task

    assert server.syncs == 1  # tried once more at the end
    assert uploader.enqueued == []
    assert [p.line_id for p in state.parked_media()] == [0, 1]
    assert state.pending_media() == []
    assert "final resync failed" in caplog.text
    assert "2 parked media file(s)" in caplog.text


async def test_parked_media_waits_out_a_restart_and_uploads_once_the_stream_resumes(tmp_path):
    pipeline, state, server, _ = build_model(tmp_path)
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, 0)])
    server.down = True
    await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(1, 3)])
    await pipeline.finish()
    await task

    # Reboot: the rescan uploads what the server can take and leaves the
    # parked files alone.
    restarted = ChannelState("chan", state.root)
    assert [p.line_id for p in restarted.parked_media("abc")] == [1, 2]

    class NoUploads:
        async def upload_media(self, *args):
            raise AssertionError("the rescan must not upload parked media")

    rescanner = MediaUploader(make_config(tmp_path), NoUploads())
    assert rescanner.rescan({"chan": restarted}) == 1  # line 0, already delivered
    assert [job.line_id for job in rescanner._queues["chan"]] == [0]

    # The stream resumes with the server back: the first line's 409 repair
    # releases lines 1-2 ahead of line 3's own media.
    server.down = False
    resumed = StreamPipeline(pipeline.config, pipeline.streamer, restarted, server, pipeline.transcriber, CheckingUploader(server))
    task = asyncio.create_task(resumed.run())
    await emit_all(resumed, [make_chunk(tmp_path, 3)])
    await resumed.finish()
    await task
    assert resumed.uploader.enqueued == [("abc", 1), ("abc", 2), ("abc", 3)]
    assert restarted.parked_media() == []


async def test_a_resumed_capture_with_no_lines_still_releases_parked_media(tmp_path):
    """Parked media from an earlier run means the server may be behind even
    if this run never posts a line (the stream ended right after resuming)."""
    pipeline, state, server, _ = build_model(tmp_path)
    server.down = True
    task = asyncio.create_task(pipeline.run())
    await emit_all(pipeline, [make_chunk(tmp_path, 0)])
    await pipeline.finish()
    await task

    server.down = False
    uploader = CheckingUploader(server)
    resumed = StreamPipeline(pipeline.config, pipeline.streamer, state, server, pipeline.transcriber, uploader)
    task = asyncio.create_task(resumed.run())
    await resumed.finish()
    await task
    assert server.syncs == 2
    assert uploader.enqueued == [("abc", 0)]


class HttpModelServer:
    """The server's worker API over HTTP, as far as this contract goes: /line
    409s unless it is the next ID, /sync replaces the transcript, and /media
    for a line it lacks fails with a 500 (SetMediaAvailable's ErrNotFound),
    after the real server has already run ffmpeg and written to storage."""

    def __init__(self):
        self.held: dict[str, list[int]] = {}
        self.down = False
        self.media: list[int] = []
        self.media_for_missing_lines: list[int] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused")
        _, kind, *rest = request.url.path.strip("/").split("/")
        if kind == "line":
            line = json.loads(request.content)
            held = self.held.setdefault(rest[0], [])
            if line["id"] != len(held):
                return httpx.Response(409, text="Server out of sync. Send current state.")
            held.append(line["id"])
            return httpx.Response(200)
        if kind == "sync":
            payload = json.loads(request.content)
            self.held[payload["streamId"]] = [rec["id"] for rec in payload["transcript"]]
            return httpx.Response(200)
        if kind == "media":
            line_id = int(rest[1])
            if line_id not in self.held.get(rest[0], []):
                self.media_for_missing_lines.append(line_id)
                return httpx.Response(500, text="Database error")
            self.media.append(line_id)
            return httpx.Response(200)
        raise AssertionError(f"unexpected request {request.method} {request.url}")


async def test_contract_media_of_lines_lost_in_an_outage_reaches_the_server(tmp_path, monkeypatch):
    """End to end over the real client and uploader: every chunk's media ends
    up on the server, and no upload is ever sent for a line it lacks."""
    import live_transcript_cloud_worker.uploader as up

    monkeypatch.setattr(up, "RETRY_BACKOFF_BASE", 0.01)
    monkeypatch.setattr(up, "RETRY_BACKOFF_CAP", 0.01)
    monkeypatch.setattr(up, "IDLE_RECHECK_SECONDS", 0.02)
    http = HttpModelServer()
    config = make_config(tmp_path)
    client = ServerClient(config, transport=httpx.MockTransport(http.handler))
    uploader = MediaUploader(config, client)
    uploader.start()
    pipeline, state, _, _ = build(tmp_path, server=client)
    pipeline.uploader = uploader
    try:
        task = asyncio.create_task(pipeline.run())
        await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(2)])
        http.down = True
        await emit_all(pipeline, [make_chunk(tmp_path, i) for i in range(2, 4)])
        http.down = False
        await emit_all(pipeline, [make_chunk(tmp_path, 4)])
        await pipeline.finish()
        await task
        assert await uploader.drain(5)
    finally:
        await uploader.stop()
        await client.aclose()

    assert http.held["abc"] == [0, 1, 2, 3, 4]
    assert sorted(http.media) == [0, 1, 2, 3, 4]
    assert http.media_for_missing_lines == []
    assert state.parked_media() == []
    assert state.pending_media() == []  # uploaded files are removed


# --- finding: network-error media exhaustion keeps the file -----------------


async def test_media_network_exhaustion_returns_retry_later(tmp_path):
    media = tmp_path / "m.ts"
    media.write_bytes(b"bytes")
    script = Script([httpx.ConnectError("down")] * 4)
    config = make_config(tmp_path)
    client = ServerClient(config, transport=httpx.MockTransport(script.handler))
    assert await client.upload_media("chan", "abc", 3, media) is MediaResult.RETRY_LATER
    assert media.exists()


async def test_media_500_exhaustion_still_drops(tmp_path):
    media = tmp_path / "m.ts"
    media.write_bytes(b"bytes")
    script = Script([(500, "ffmpeg")] * 4)
    config = make_config(tmp_path)
    client = ServerClient(config, transport=httpx.MockTransport(script.handler))
    assert await client.upload_media("chan", "abc", 3, media) is MediaResult.DROP


# --- finding: uploader requeues RETRY_LATER and keeps the file --------------


class OutageServer:
    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    async def upload_media(self, key, stream_id, line_id, path):
        self.calls += 1
        if self.calls <= self.failures:
            return MediaResult.RETRY_LATER
        return MediaResult.OK


async def test_uploader_retry_later_requeues_until_server_returns(tmp_path, monkeypatch):
    import live_transcript_cloud_worker.uploader as up

    monkeypatch.setattr(up, "RETRY_BACKOFF_BASE", 0.01)
    monkeypatch.setattr(up, "RETRY_BACKOFF_CAP", 0.01)
    monkeypatch.setattr(up, "IDLE_RECHECK_SECONDS", 0.02)
    config = make_config(tmp_path)
    server = OutageServer(failures=2)
    uploader = MediaUploader(config, server)
    uploader.start()
    path = tmp_path / "m.ts"
    path.write_bytes(b"x")
    uploader.enqueue("a", "s", 0, path)
    assert await uploader.drain(5)
    await uploader.stop()
    assert server.calls == 3
    assert not path.exists()  # uploaded on the third try, then removed


# --- finding: pipeline survives per-chunk internal errors -------------------


async def test_pipeline_survives_broken_transcription_result(tmp_path):
    class BrokenThenGood:
        calls = 0

        async def transcribe(self, wav):
            BrokenThenGood.calls += 1
            if BrokenThenGood.calls == 1:
                return [("not-a-float", "boom")]  # breaks Segment building
            return [(0.0, "fine")]

    pipeline, state, server, _ = build(tmp_path, transcriber=BrokenThenGood())
    chunks = [make_chunk(tmp_path, i) for i in range(2)]
    await run_pipeline(pipeline, chunks)
    # The broken chunk is dropped before an ID is assigned; the next chunk
    # takes line 0 and the sequence stays gapless.
    assert [wire["id"] for _, wire in server.lines] == [0]
    assert server.lines[0][1]["segments"][0]["text"] == "fine"
    assert not chunks[0].path.exists()


# --- finding: unexpected provider exceptions retry and fall back ------------


class ExplodingProvider:
    name = "exploding"
    calls = 0

    async def transcribe(self, wav):
        ExplodingProvider.calls += 1
        raise KeyError("results")  # not a TranscriptionError


class GoodProvider:
    name = "good"

    async def transcribe(self, wav):
        return [(0.0, "ok")]


async def test_unexpected_provider_exception_is_retried_then_falls_back():
    service = TranscriptionService.__new__(TranscriptionService)
    service._config = TranscriptionConfig(max_retries=1, provider_options={"deepgram": {"api_key": "k"}})
    ExplodingProvider.calls = 0
    service._providers = [ExplodingProvider(), GoodProvider()]
    assert await service.transcribe(b"wav") == [(0.0, "ok")]
    assert ExplodingProvider.calls == 2  # initial + 1 retry, then fallback


# --- finding: /events tolerates non-dict 200 bodies -------------------------


async def test_events_non_dict_body_returns_none(tmp_path):
    script = Script([(200, ["not", "a", "dict"])])
    config = make_config(tmp_path)
    client = ServerClient(config, transport=httpx.MockTransport(script.handler))
    assert await client.get_events(["chan"], 0, 25) is None
