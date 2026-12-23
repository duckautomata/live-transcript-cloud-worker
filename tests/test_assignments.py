"""Sharing channels with other workers: who may work on what, and handing a
stream over when it cannot be started here. The server's side is documented in
live-transcript-server's README, "Worker Assignment"."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from conftest import make_config

from live_transcript_cloud_worker import server_client as sc
from live_transcript_cloud_worker import transcribe as tr
from live_transcript_cloud_worker import watcher as watcher_module
from live_transcript_cloud_worker.assignments import Assignments
from live_transcript_cloud_worker.config import ConfigError, IncomingPollingConfig, ServerConfig, load_config
from live_transcript_cloud_worker.cookieauth import REPORT_DEAD_JAR_FOR_SECONDS, CookieAuth, CookieAuthTracker
from live_transcript_cloud_worker.events import EventsListener
from live_transcript_cloud_worker.heartbeat import heartbeat_loop
from live_transcript_cloud_worker.models import Chunk, Line, MediaType, ProbeResult, StreamInfo
from live_transcript_cloud_worker.pipeline import StreamPipeline
from live_transcript_cloud_worker.server_client import LineResult, LocalClient, MediaResult, ServerClient
from live_transcript_cloud_worker.state import ChannelState
from live_transcript_cloud_worker.transcribe import TranscriptionService
from live_transcript_cloud_worker.watcher import ChannelWatcher
from live_transcript_cloud_worker.ytdlp import ProbeOutcome

URL = "https://www.youtube.com/watch?v=abc"
LINE = Line(id=0, timestamp=1, segments=(), vod_accurate=False)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(sc, "_backoff", lambda *a, **k: 0.0)


def shared_config(tmp_path, **server):
    return make_config(
        tmp_path,
        server=ServerConfig(
            api_key="k", url="http://s.test", worker_name="cloud-1", incoming_polling=IncomingPollingConfig(enabled=True), **server
        ),
    )


def client(tmp_path, handler) -> ServerClient:
    return ServerClient(shared_config(tmp_path), transport=httpx.MockTransport(handler))


# ------------------------------------------------------------------ client


async def test_every_request_names_the_worker(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.headers.get("X-Worker-ID"))
        return httpx.Response(204)

    c = client(tmp_path, handler)
    await c.ack_restart("chan")
    await c.get_events(["chan"], 0, 0)
    assert seen == ["cloud-1", "cloud-1"]


async def test_an_unnamed_worker_sends_no_name(tmp_path):
    def handler(request):
        assert "X-Worker-ID" not in request.headers
        return httpx.Response(204)

    await ServerClient(make_config(tmp_path), transport=httpx.MockTransport(handler)).ack_restart("chan")


async def test_heartbeat_answer_says_which_channels_are_ours(tmp_path):
    answer = {"worker": "cloud-1", "channels": {"a": {"assigned": True}, "b": {"assigned": False}}}
    c = client(tmp_path, lambda r: httpx.Response(200, json=answer))
    await c.post_status("1", "b", ["a", "b", "c"])
    assert [c.assignments.assigned(k) for k in "abc"] == [True, False, True]


@pytest.mark.parametrize("body", ["Status updated", "[]", '{"channels": null}', '{"channels": {"a": 1}}'])
async def test_an_older_servers_heartbeat_answer_changes_nothing(tmp_path, body):
    c = client(tmp_path, lambda r: httpx.Response(200, text=body))
    await c.post_status("1", "b", ["a"])
    assert c.assignments.assigned("a")


async def test_423_is_final_and_recorded(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(423, text="Not assigned")

    c = client(tmp_path, handler)
    assert not await c.activate("chan", "abc", "T", 1, MediaType.AUDIO)
    assert not c.assignments.assigned("chan")
    assert await c.post_line("chan", "abc", LINE) is LineResult.REFUSED
    assert await c.delete_incoming("chan", URL)  # not ours to remove: done
    assert len(calls) == 3  # none retried


async def test_media_of_another_workers_stream_is_dropped(tmp_path):
    media = tmp_path / "m.ts"
    media.write_bytes(b"x")
    c = client(tmp_path, lambda r: httpx.Response(423))
    assert await c.upload_media("chan", "abc", 0, media) is MediaResult.DROP
    assert c.assignments.assigned("chan")  # an old stream says nothing about the channel


async def test_start_failed_returns_whether_the_channel_is_still_ours(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"assigned": False})

    c = client(tmp_path, handler)
    assert not await c.start_failed("chan", "no cookies")
    assert bodies == [{"reason": "no cookies", "temporary": False}]
    old = client(tmp_path, lambda r: httpx.Response(404))
    assert await old.start_failed("chan", "x") is None


# --------------------------------------------------------------- reporting


async def test_events_assignment_reads_the_answer(tmp_path):
    stop = asyncio.Event()

    class Server:
        asked = []
        script = [({"chan": ["assignment"]}, 7)]

        async def get_events(self, keys, since, wait):
            if not self.script:
                stop.set()
                return {}, since
            return self.script.pop(0)

        async def get_incoming(self, key):
            self.asked.append(key)
            return []

    server = Server()
    listener = EventsListener(make_config(tmp_path), server, {"chan": object()}, stop)
    await asyncio.wait_for(listener.run(), 5)
    assert server.asked == ["chan"]


async def test_heartbeat_reports_cookies_and_signals_the_first_answer():
    stop, first = asyncio.Event(), asyncio.Event()
    sent = {}

    class Server:
        async def post_status(self, version, built, keys, **kwargs):
            sent.update(kwargs)
            stop.set()

    cookies = CookieAuthTracker()
    cookies.observe(CookieAuth.ROTATED)
    await asyncio.wait_for(heartbeat_loop(Server(), ["chan"], stop, cookies, None, first), 5)
    assert first.is_set()
    assert sent["cookie_state"] == "rotated"


@pytest.mark.parametrize("where", ["server", "prober"])
async def test_heartbeat_survives_an_unexpected_error(where):
    """A heartbeat that stopped would make a healthy worker look offline."""
    stop, first = asyncio.Event(), asyncio.Event()

    def fail(at):
        if at == where:
            stop.set()
            raise RuntimeError("boom")

    class Server:
        async def post_status(self, *args, **kwargs):
            fail("server")

    class Prober:
        def poll_jar(self):
            fail("prober")
            return 0

    await asyncio.wait_for(heartbeat_loop(Server(), ["chan"], stop, CookieAuthTracker(), Prober(), first_beat=first), 5)
    assert first.is_set()


def test_a_dead_jar_is_reported_until_replaced_or_stale(monkeypatch):
    cookies = CookieAuthTracker()
    cookies.observe(CookieAuth.ROTATED, jar_generation=2)
    assert cookies.reported(2)[0] is CookieAuth.ROTATED
    assert cookies.reported(3) == (CookieAuth.NA, "")
    assert cookies.degraded  # its own probes still distrust the jar until one succeeds
    later = time.time() + REPORT_DEAD_JAR_FOR_SECONDS + 1
    monkeypatch.setattr("live_transcript_cloud_worker.cookieauth.time.time", lambda: later)
    assert cookies.reported(2)[0] is CookieAuth.NA


@pytest.mark.parametrize(
    "retryable,temporary",
    [([False], False), ([True], True), ([False, True], True), ([True, False], True), ([False, False], False)],
)
async def test_only_a_provider_that_is_down_may_come_back(tmp_path, monkeypatch, retryable, temporary):
    """Unlike a bad key or an empty account. With a fallback, one is enough."""
    service = TranscriptionService(make_config(tmp_path).transcription)
    service._providers = [SimpleNamespace(name=f"p{i}", retryable=r) for i, r in enumerate(retryable)]

    async def attempt(provider, wav):
        raise tr.TranscriptionError(f"{provider.name} failed", retryable=provider.retryable)

    monkeypatch.setattr(service, "_with_retries", attempt)
    assert await service.transcribe(b"") is None
    assert service.last_error == "; ".join(f"p{i} failed" for i in range(len(retryable)))
    assert service.last_error_temporary is temporary
    await service.aclose()


# ---------------------------------------------------------------- pipeline


class Server:
    """The server as one channel sees it."""

    def __init__(self, assignments: Assignments, urls=(URL,), backup=True, waits=0) -> None:
        self.assignments = assignments
        self.urls = list(urls)
        self.backup = backup  # another worker can take the channel
        self.waits = waits  # how often a temporary failure leaves it here
        self.old = False  # a server from before assignments
        self.lines, self.failed, self.calls = [], [], []
        self.line_result = LineResult.OK

    async def post_line(self, key, stream_id, line):
        self.lines.append(line)
        return self.line_result

    async def sync(self, key, payload):
        self.calls.append("sync")
        return True

    async def start_failed(self, key, reason, temporary=False):
        self.failed.append(reason)
        self.temporary = temporary
        if self.old:
            return None
        if temporary and not self.backup and len(self.failed) <= self.waits:
            return True
        self.assignments.note(key, False)
        return False

    async def activate(self, *args):
        self.calls.append("activate")
        return True

    async def deactivate(self, key, stream_id):
        self.calls.append("deactivate")
        return True

    async def get_incoming(self, key):
        self.calls.append("incoming")
        return list(self.urls) if self.assignments.assigned(key) else []

    async def delete_incoming(self, key, url):
        self.calls.append("delete")
        self.urls.remove(url)
        return True


class Transcriber:
    """Fails while ``results`` says None; its last entry repeats."""

    last_error = "HTTP 401"

    def __init__(self, *results, temporary=False):
        self.results = list(results)
        self.last_error_temporary = temporary

    async def transcribe(self, wav):
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class Uploader:
    def __init__(self):
        self.lines = []

    def enqueue(self, key, stream_id, line_id, path):
        self.lines.append(line_id)


def chunk(tmp_path, i):
    path = tmp_path / f"c{i}.ts"
    path.write_bytes(b"ts")
    return Chunk("chan", "abc", path, 1000.0 + i * 6.0, 6.0, False, MediaType.AUDIO, b"\0\0")


async def run_chunks(tmp_path, transcriber, count, server=None):
    server = server or Server(Assignments(), backup=False)
    state = ChannelState("chan", tmp_path / "tmp" / "chan")
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    config = make_config(tmp_path)
    pipeline = StreamPipeline(config, config.streamers[0], state, server, transcriber, Uploader())
    task = asyncio.create_task(pipeline.run())
    chunks = [chunk(tmp_path, i) for i in range(count)]
    for c in chunks:
        await pipeline.emit(c)
    await pipeline.finish()
    await asyncio.wait_for(task, 10)
    return pipeline, server, chunks


@pytest.mark.parametrize("temporary", [False, True])
async def test_a_stream_that_cannot_be_started_is_given_up(tmp_path, temporary):
    pipeline, server, chunks = await run_chunks(tmp_path, Transcriber(None, temporary=temporary), 5)
    assert server.lines == [] and not pipeline.landed
    assert pipeline.refused  # which ends the capture
    assert server.failed == ["transcription is failing: HTTP 401"]  # said once
    assert server.temporary is temporary
    assert not any(c.path.exists() for c in chunks)


async def test_a_service_that_is_down_is_waited_for_while_the_server_says_so(tmp_path):
    server = Server(Assignments(), backup=False, waits=4)
    pipeline, _, _ = await run_chunks(tmp_path, Transcriber(None, None, None, None, [(0.0, "hi")], temporary=True), 6, server)
    assert [line.id for line in server.lines] == [0, 1, 2, 3, 4, 5]
    assert [len(line.segments) for line in server.lines] == [0, 0, 0, 0, 1, 1]
    assert pipeline.uploader.lines == [0, 1, 2, 3, 4, 5]
    assert len(server.failed) == 2 and pipeline.landed

    server = Server(Assignments(), backup=False, waits=2)
    pipeline, _, chunks = await run_chunks(tmp_path, Transcriber(None, temporary=True), 8, server)
    assert server.lines == [] and pipeline.refused and len(server.failed) == 3
    assert not any(c.path.exists() for c in chunks)


async def test_an_older_server_gets_empty_lines_as_before(tmp_path):
    server = Server(Assignments())
    server.old = True
    pipeline, _, _ = await run_chunks(tmp_path, Transcriber(None, temporary=True), 5, server)
    assert [line.id for line in server.lines] == [0, 1, 2, 3, 4] and pipeline.landed
    assert len(server.failed) == 1


async def test_a_few_failures_only_delay_the_first_lines(tmp_path):
    _, server, _ = await run_chunks(tmp_path, Transcriber(None, None, [(0.0, "hi")]), 4)
    assert [len(line.segments) for line in server.lines] == [0, 0, 1, 1]
    assert server.failed == []


async def test_silence_counts_as_transcribed(tmp_path):
    _, server, _ = await run_chunks(tmp_path, Transcriber([]), 1)
    assert len(server.lines) == 1


async def test_a_refused_line_ends_the_streams_output(tmp_path):
    server = Server(Assignments())
    server.line_result = LineResult.REFUSED
    pipeline, _, chunks = await run_chunks(tmp_path, Transcriber([]), 4, server)
    assert pipeline.refused and not pipeline.landed
    assert len(server.lines) == 1 and server.calls == []
    assert not any(c.path.exists() for c in chunks)


# ----------------------------------------------------------------- watcher


class Prober:
    jar_generation = 0

    def __init__(self, *outcomes, cookies=None):
        self.outcomes = list(outcomes)
        self.cookies = cookies or CookieAuthTracker()
        self.probes = 0

    async def probe(self, url, state=None):
        self.probes += 1
        return self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]


LIVE = ProbeOutcome(ProbeResult.LIVE, StreamInfo(url=URL, stream_id="abc", title="T", start_time=1000))
OFFLINE = ProbeOutcome(ProbeResult.OFFLINE, StreamInfo(url=URL), confirmed_offline=True)


def make_watcher(tmp_path, monkeypatch, prober, transcriber, backup=True, chunks=50):
    """A watcher whose capture yields a chunk every few milliseconds."""
    config = shared_config(tmp_path)
    assignments = Assignments()
    server = Server(assignments, backup=backup)

    async def capture(config, streamer, state, info, emit, should_stop):
        for i in range(chunks):
            if should_stop():
                return
            await emit(chunk(tmp_path, i))
            await asyncio.sleep(0.005)

    monkeypatch.setattr(watcher_module, "capture_stream", capture)
    monkeypatch.setattr(watcher_module, "TICK_SECONDS", 0.02)
    state = ChannelState("chan", tmp_path / "tmp" / "chan")
    w = ChannelWatcher(config, config.streamers[0], state, server, prober, transcriber, Uploader(), asyncio.Event(), assignments)
    return w, server, assignments


async def eventually(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


async def stop(w, task):
    w.stop_event.set()
    await asyncio.wait_for(task, 5)


async def test_a_backup_neither_probes_nor_captures_until_given_the_channel(tmp_path, monkeypatch):
    prober = Prober(LIVE)
    w, server, assignments = make_watcher(tmp_path, monkeypatch, prober, Transcriber([]))
    assignments.note("chan", False)
    task = asyncio.create_task(w.run())
    await asyncio.sleep(0.2)
    assert prober.probes == 0 and server.calls == []
    assignments.note("chan", True)
    await eventually(lambda: len(server.lines) > 3)
    await stop(w, task)


async def test_a_worker_that_cannot_transcribe_hands_the_stream_over(tmp_path, monkeypatch):
    """The provider is down: no line is sent, the backup gets the stream, and
    this worker neither ends it nor touches the queue."""
    prober = Prober(LIVE)
    w, server, _ = make_watcher(tmp_path, monkeypatch, prober, Transcriber(None))
    task = asyncio.create_task(w.run())
    await eventually(lambda: w._standing_by)
    await asyncio.sleep(0.1)
    assert server.lines == [] and len(server.failed) == 1 and prober.probes == 1
    assert "deactivate" not in server.calls and "delete" not in server.calls
    await stop(w, task)
    assert "deactivate" not in server.calls


async def test_a_captured_stream_is_not_dropped_when_the_channel_moves(tmp_path, monkeypatch):
    prober = Prober(LIVE, OFFLINE)
    w, server, assignments = make_watcher(tmp_path, monkeypatch, prober, Transcriber([]), chunks=40)
    task = asyncio.create_task(w.run())
    await eventually(lambda: server.lines)
    assignments.note("chan", False)
    await eventually(lambda: "delete" in server.calls)
    assert len(server.lines) == 40  # to the end, then cleaned up after itself
    assert server.calls[-2:] == ["deactivate", "delete"]
    await stop(w, task)


async def test_dead_cookies_hand_the_stream_over(tmp_path, monkeypatch):
    cookies = CookieAuthTracker()
    cookies.observe(CookieAuth.ROTATED)
    prober = Prober(OFFLINE, cookies=cookies)
    w, server, _ = make_watcher(tmp_path, monkeypatch, prober, Transcriber([]))
    task = asyncio.create_task(w.run())
    await eventually(lambda: w._standing_by)
    assert "YouTube cookies are rotated" in server.failed[0]
    assert not server.temporary
    assert server.urls == [URL]  # still there for the backup
    await stop(w, task)


async def test_an_empty_queue_answer_on_losing_the_channel_ends_nothing(tmp_path, monkeypatch):
    w, server, assignments = make_watcher(tmp_path, monkeypatch, Prober(OFFLINE), Transcriber([]))
    await w._refresh_incoming()
    w.state.start_new_stream("abc", "T", 1, MediaType.AUDIO)
    assignments.note("chan", False)
    await w._refresh_incoming()
    assert "deactivate" not in server.calls


# ------------------------------------------------------------------ config


def write_config(tmp_path, name):
    path = tmp_path / "config" / "c.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        f"server: {{apiKey: k, url: 'http://s.test', worker_name: {name!r}}}\n"
        "transcription: {provider: deepgram, deepgram: {api_key: d}}\n"
        "streamers: [{key: chan, urls: [u]}]\n"
    )
    return path


def test_worker_name_config(tmp_path, monkeypatch):
    monkeypatch.delenv("LT_WORKER_NAME", raising=False)
    assert load_config(write_config(tmp_path, "cloud-1")).server.worker_name == "cloud-1"
    with pytest.raises(ConfigError, match="worker_name"):
        load_config(write_config(tmp_path, "cloud 1"))
    monkeypatch.setenv("LT_WORKER_NAME", "other")
    assert load_config(write_config(tmp_path, "cloud-1")).server.worker_name == "other"


async def test_local_mode_owns_every_channel(tmp_path):
    local = LocalClient(make_config(tmp_path))
    assert await local.start_failed("chan", "x") is None and local.assignments.assigned("chan")
