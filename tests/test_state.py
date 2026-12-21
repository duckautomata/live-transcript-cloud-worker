from __future__ import annotations

import json
from pathlib import Path

import pytest

from live_transcript_cloud_worker.models import Line, MediaType, Segment
from live_transcript_cloud_worker.state import ChannelState


def line(i: int, ts: int = 1000) -> Line:
    return Line(id=i, timestamp=ts + i * 6, segments=(Segment(ts + i * 6, f"line {i}"),), vod_accurate=True)


@pytest.fixture
def state(tmp_path: Path) -> ChannelState:
    return ChannelState("chan", tmp_path / "chan")


def test_fresh_state(state: ChannelState):
    assert state.stream_id == ""
    assert state.next_line_id == 0
    assert state.transcript == []


def test_append_and_reload(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "Title", 1000, MediaType.AUDIO)
    state.append_line(line(0))
    state.append_line(line(1))

    reloaded = ChannelState("chan", tmp_path / "chan")
    assert reloaded.stream_id == "abc"
    assert reloaded.next_line_id == 2
    assert reloaded.transcript[1].segments[0].text == "line 1"
    assert reloaded.is_live


def test_append_rejects_gap(state: ChannelState):
    state.start_new_stream("abc", "T", 1000, MediaType.NONE)
    state.append_line(line(0))
    with pytest.raises(ValueError):
        state.append_line(line(2))


def test_torn_final_record_is_truncated(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.NONE)
    state.append_line(line(0))
    state.append_line(line(1))
    path = tmp_path / "chan" / "transcript.jsonl"
    with open(path, "ab") as f:
        f.write(b'{"id": 2, "timestamp": 101')  # crash mid-write

    reloaded = ChannelState("chan", tmp_path / "chan")
    assert reloaded.next_line_id == 2
    # The torn tail is gone; a subsequent append stays consistent.
    reloaded.append_line(line(2))
    records = [json.loads(rec) for rec in path.read_bytes().splitlines() if rec.strip()]
    assert [r["id"] for r in records] == [0, 1, 2]


def test_id_discontinuity_truncates(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.NONE)
    state.append_line(line(0))
    path = tmp_path / "chan" / "transcript.jsonl"
    with open(path, "ab") as f:
        f.write(json.dumps(line(5).to_wire()).encode() + b"\n")

    reloaded = ChannelState("chan", tmp_path / "chan")
    assert reloaded.next_line_id == 1


def _chunk_file(tmp_path: Path, name: str) -> Path:
    src = tmp_path / "chan" / "segments" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"ts-bytes")
    return src


def test_new_stream_resets_everything(state: ChannelState, tmp_path: Path, caplog):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    state.append_line(line(0))
    state.append_line(line(1))
    state.enqueue_media("abc", 0, _chunk_file(tmp_path, "a.ts"))
    state.park_media("abc", 1, _chunk_file(tmp_path, "b.ts"))
    (state.queue_dir / "junk.bin").write_bytes(b"junk")

    state.start_new_stream("def", "T2", 2000, MediaType.AUDIO)
    assert state.next_line_id == 0
    assert state.transcript == []
    # Parked media needed a /sync of abc's transcript, which is gone now...
    assert state.parked_media() == []
    assert not (state.queue_dir / "abc__000001.parked.ts").exists()
    assert not (state.queue_dir / "junk.bin").exists()
    assert "discarded 1 parked media file(s)" in caplog.text
    # ...but media whose line is on the server is still deliverable: the
    # server keeps past streams, and the uploader still owns the file.
    assert [(p.stream_id, p.line_id) for p in state.pending_media()] == [("abc", 0)]


def test_new_stream_drops_media_older_than_the_previous_stream(state: ChannelState, tmp_path: Path, caplog):
    """Only the stream just ended keeps its upload-ready media: anything older
    had a whole stream's time to upload, and would otherwise pile up on disk
    and in every boot's rescan."""
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    state.enqueue_media("abc", 0, _chunk_file(tmp_path, "a.ts"))
    state.enqueue_media("abc", 1, _chunk_file(tmp_path, "b.ts"))
    state.start_new_stream("def", "T2", 2000, MediaType.AUDIO)
    state.enqueue_media("def", 0, _chunk_file(tmp_path, "c.ts"))
    assert sorted((p.stream_id, p.line_id) for p in state.pending_media()) == [("abc", 0), ("abc", 1), ("def", 0)]
    assert "never uploaded" not in caplog.text

    state.start_new_stream("ghi", "T3", 3000, MediaType.AUDIO)
    assert [(p.stream_id, p.line_id) for p in state.pending_media()] == [("def", 0)]
    assert not (state.queue_dir / "abc__000000.ts").exists()
    assert "discarded 2 media file(s) of streams before the previous one" in caplog.text


def test_purge_without_a_previous_stream_keeps_every_upload(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    state.enqueue_media("abc", 0, _chunk_file(tmp_path, "a.ts"))
    state.purge_media_queue()
    assert [(p.stream_id, p.line_id) for p in state.pending_media()] == [("abc", 0)]


def test_parked_media_is_kept_apart_from_the_upload_queue(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    src = _chunk_file(tmp_path, "c.ts")
    dest = state.park_media("abc", 3, src)
    assert not src.exists()
    assert dest == state.queue_dir / "abc__000003.parked.ts"
    assert dest.exists()
    assert state.pending_media() == []
    assert [(p.stream_id, p.line_id) for p in state.parked_media()] == [("abc", 3)]

    # Durable: a restarted worker still knows it is parked, not uploadable.
    reloaded = ChannelState("chan", tmp_path / "chan")
    assert [(p.stream_id, p.line_id, p.path) for p in reloaded.parked_media()] == [("abc", 3, dest)]
    assert reloaded.pending_media() == []


def test_release_parked_media_moves_only_lines_the_server_holds(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    for line_id in (5, 2, 7):
        state.park_media("abc", line_id, _chunk_file(tmp_path, f"{line_id}.ts"))
    state.park_media("old", 1, _chunk_file(tmp_path, "old.ts"))

    assert state.release_parked_media("abc", 1) == []
    released = state.release_parked_media("abc", 5)
    assert [(p.stream_id, p.line_id) for p in released] == [("abc", 2), ("abc", 5)]
    for media in released:
        assert media.path == state.queue_dir / f"abc__{media.line_id:06d}.ts"
        assert media.path.exists()
    assert [p.line_id for p in state.pending_media()] == [2, 5]
    # Another stream's media and later lines stay parked.
    assert [(p.stream_id, p.line_id) for p in state.parked_media()] == [("old", 1), ("abc", 7)]
    assert [p.line_id for p in state.parked_media("abc")] == [7]
    # Released media never comes back as parked after a restart.
    reloaded = ChannelState("chan", tmp_path / "chan")
    assert [(p.stream_id, p.line_id) for p in reloaded.parked_media()] == [("old", 1), ("abc", 7)]


def test_release_skips_parked_media_removed_by_hand(state: ChannelState, tmp_path: Path):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    gone = state.park_media("abc", 0, _chunk_file(tmp_path, "0.ts"))
    state.park_media("abc", 1, _chunk_file(tmp_path, "1.ts"))
    gone.unlink()
    assert [p.line_id for p in state.release_parked_media("abc", 1)] == [1]
    assert state.parked_media() == []


def test_same_stream_refresh_keeps_transcript(state: ChannelState):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    state.append_line(line(0))
    state.refresh_stream("New title", 1000)
    assert state.next_line_id == 1
    assert state.stream_title == "New title"


def test_media_queue_roundtrip(state: ChannelState, tmp_path: Path):
    src = tmp_path / "chan" / "segments" / "chunk000001.ts"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"data")
    dest = state.enqueue_media("abc", 7, src)
    assert not src.exists()
    assert dest.exists()

    pending = state.pending_media()
    assert len(pending) == 1
    assert pending[0].stream_id == "abc"
    assert pending[0].line_id == 7


def test_pending_media_ignores_tmp_and_foreign(state: ChannelState):
    (state.queue_dir / "abc__000001.ts.tmp").write_bytes(b"partial")
    (state.queue_dir / "junk.bin").write_bytes(b"junk")
    (state.queue_dir / "abc__000002.ts").write_bytes(b"good")
    pending = state.pending_media()
    assert [p.line_id for p in pending] == [2]


def test_sync_payload_shape(state: ChannelState):
    state.start_new_stream("abc", "T", 1000, MediaType.AUDIO)
    state.append_line(line(0))
    payload = state.sync_payload()
    assert payload["streamId"] == "abc"
    assert payload["startTime"] == "1000"  # string, per wire format
    assert payload["isLive"] is True
    assert payload["transcript"][0]["id"] == 0
    assert payload["transcript"][0]["mediaAvailable"] is False


def test_corrupt_meta_starts_fresh(tmp_path: Path):
    root = tmp_path / "chan"
    root.mkdir()
    (root / "meta.json").write_bytes(b"{not json")
    state = ChannelState("chan", root)
    assert state.stream_id == ""


def test_remove_legacy_dash_files(tmp_path: Path, caplog):
    """The removed DASH capture's leftovers go at boot; nothing else does."""
    root = tmp_path / "chan"
    fragments = root / "fragments"
    fragments.mkdir(parents=True)
    (fragments / "vid1.f140.Frag7").write_bytes(b"frag")
    (fragments / "merged_7.ts").write_bytes(b"ts")
    (root / "dash_state.json").write_text('{"stream_id": "vid1", "last_sequence": 7}')
    (root / "youtube_timeline_state.json").write_text('{"stream_id": "vid1", "next_sequence": 8}')
    state = ChannelState("chan", root)

    with caplog.at_level("INFO"):
        state.remove_legacy_dash_files()

    assert not fragments.exists()
    assert not (root / "dash_state.json").exists()
    assert (root / "youtube_timeline_state.json").exists()
    assert state.queue_dir.is_dir() and state.segments_dir.is_dir()
    assert "removed leftovers of the old DASH capture: fragments/, dash_state.json" in caplog.text

    # Nothing left: a no-op that logs nothing.
    caplog.clear()
    state.remove_legacy_dash_files()
    assert "DASH" not in caplog.text
