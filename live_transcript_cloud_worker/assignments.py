"""Which channels are this worker's.

Several workers can list the same channel; the server gives it to one of them
and keeps the others as backups. It says which in the answer to every
heartbeat and queue read, and refuses the rest with 423. ServerClient records
what it hears here, and the watchers act on it.

A channel nothing has been said about counts as ours: that is a server from
before assignments, or one that has not answered yet, and either way a request
that should not be made is refused by the server itself.
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


class Assignments:
    def __init__(self) -> None:
        self._assigned: dict[str, bool] = {}
        self._changed: dict[str, asyncio.Event] = {}

    def assigned(self, key: str) -> bool:
        return self._assigned.get(key, True)

    def changed(self, key: str) -> asyncio.Event:
        """Set whenever the channel is given or taken; the waiter clears it."""
        return self._changed.setdefault(key, asyncio.Event())

    def note(self, key: str, assigned: bool) -> None:
        """Record what the server just said about a channel."""
        known = key in self._assigned
        if known and self._assigned[key] == assigned:
            return
        was = self.assigned(key)
        self._assigned[key] = assigned
        if assigned != was:
            self.changed(key).set()
        if assigned:
            logger.info("[%s] this worker has the channel", key)
        else:
            logger.info("[%s] this worker does not have the channel; standing by as a backup", key)
