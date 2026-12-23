"""Worker heartbeat: POST /status every 60 s, from a task independent of
capture, so a stalled download can never make the worker look offline
(docs/01: the server alerts past 5 minutes of silence)."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from . import app_version, build_time
from .cookieauth import CookieAuthTracker

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 60.0


async def heartbeat_loop(
    server,
    keys: list[str],
    stop_event: asyncio.Event,
    cookies: CookieAuthTracker | None = None,
    prober=None,
    first_beat: asyncio.Event | None = None,
) -> None:
    """``first_beat`` is set once the first heartbeat was answered or failed:
    its answer says which channels are this worker's, so the watchers start
    after it."""
    version = app_version()
    built = build_time()
    while not stop_event.is_set():
        # Cookie health rides the heartbeat rather than getting its own
        # endpoint: it already runs at the right cadence, already covers every
        # key in one request, and it answers "is no cookie report a dead cookie
        # or a dead reporter?" for free -- a missing heartbeat is already an
        # alert of its own.
        #
        # Dead cookies also decide which worker gets a channel: the server skips
        # this one until they are replaced. A transcription provider that is
        # down is not reported, as only the next stream shows whether it is back.
        try:
            cookie_state, cookie_reason = (None, "")
            if cookies is not None:
                state, cookie_reason = cookies.reported(prober.poll_jar() if prober is not None else 0)
                cookie_state = state.value
            await server.post_status(
                version,
                built,
                keys,
                cookie_state=cookie_state,
                cookie_reason=cookie_reason,
            )
        except Exception:
            logger.exception("heartbeat failed; trying again in %.0fs", INTERVAL_SECONDS)
        if first_beat is not None:
            first_beat.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=INTERVAL_SECONDS)
