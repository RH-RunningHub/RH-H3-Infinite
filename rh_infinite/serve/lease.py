"""Single-Writer Cooperative GPU Lease Lock (`rh_infinite/serve/lease.py`).

Guarantees that Live Studio, Cinema Engine, Single-GPU Output, and Eval clients never contend on
resident GPUs simultaneously (eliminating OOM) while supporting sub-second graceful handoff:
  - When Cinema calls `acquire(owner="cinema_job", role="cinema", preempt=True)`:
    1. LeaseManager marks `preempt_requested_by = "cinema_job"`.
    2. Live Driver sees `lease_preempted=True` on its active `generate_window` response (or status poll),
       pauses cleanly right after its current window, and calls `release("live_driver")` in <0.2s.
    3. Cinema's waiting `acquire()` wakes up immediately and owns the resident GPUs cleanly.
  - Auto-expires abandoned leases after `lease_ttl_s` or immediately if a local PID owner has exited.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass

_PID_OWNER_RE = re.compile(r"^(?:live|cinema|eval|cli|realita|quick)(?:_[A-Za-z0-9.-]+)*_(\d+)$")


def _local_owner_is_dead(owner: str | None) -> bool:
    """Return True if `owner` encodes a local PID (`<role>_<pid>`) that no longer exists."""
    if not owner:
        return False
    m = _PID_OWNER_RE.match(owner)
    if not m:
        return False
    pid = int(m.group(1))
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False


@dataclass
class LeaseState:
    holder: str | None = None
    role: str | None = None
    acquired_at: float | None = None
    last_activity_at: float | None = None
    preempt_requested_by: str | None = None
    preempt_requested_role: str | None = None


class LeaseManager:
    """Thread-safe cooperative single-writer lease lock with preemption & TTL safety."""

    def __init__(self, *, lease_ttl_s: float = 300.0) -> None:
        self._cond = threading.Condition()
        self._state = LeaseState()
        self._ttl_s = max(10.0, float(lease_ttl_s))

    def _expire_if_stale_locked(self, now: float) -> None:
        if self._state.holder is not None and self._state.last_activity_at is not None:
            if (now - self._state.last_activity_at) > self._ttl_s or _local_owner_is_dead(self._state.holder):
                self._state.holder = None
                self._state.role = None
                self._state.acquired_at = None
                self._state.last_activity_at = None
                self._state.preempt_requested_by = None
                self._state.preempt_requested_role = None

    def acquire(
        self,
        *,
        owner: str,
        role: str = "live",
        preempt: bool = True,
        timeout_s: float = 20.0,
    ) -> tuple[bool, LeaseState]:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._cond:
            while True:
                now = time.time()
                self._expire_if_stale_locked(now)

                # Free or re-entrant acquire by same owner
                if self._state.holder is None or self._state.holder == owner:
                    self._state.holder = owner
                    self._state.role = role
                    if self._state.acquired_at is None:
                        self._state.acquired_at = now
                    self._state.last_activity_at = now
                    if self._state.preempt_requested_by == owner:
                        self._state.preempt_requested_by = None
                        self._state.preempt_requested_role = None
                    return True, self._snapshot_locked()

                if not preempt:
                    return False, self._snapshot_locked()

                # Signal cooperative preemption to current holder and wait
                self._state.preempt_requested_by = owner
                self._state.preempt_requested_role = role
                self._cond.notify_all()

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._state.preempt_requested_by == owner:
                        self._state.preempt_requested_by = None
                        self._state.preempt_requested_role = None
                    return False, self._snapshot_locked()
                self._cond.wait(timeout=min(remaining, 0.25))

    def touch(self, owner: str) -> bool:
        """Refresh lease activity timestamp; returns True if owner is currently preempted."""
        with self._cond:
            if self._state.holder == owner:
                self._state.last_activity_at = time.time()
                return bool(
                    self._state.preempt_requested_by is not None
                    and self._state.preempt_requested_by != owner
                )
            return False

    def is_preempted(self, owner: str) -> bool:
        with self._cond:
            return bool(
                self._state.holder == owner
                and self._state.preempt_requested_by is not None
                and self._state.preempt_requested_by != owner
            )

    def check_owner(self, owner: str) -> bool:
        """Return True if `owner` holds the lease or the lease is currently unowned (auto-grants)."""
        with self._cond:
            now = time.time()
            self._expire_if_stale_locked(now)
            if self._state.holder is None:
                self._state.holder = owner
                self._state.role = "implicit"
                self._state.acquired_at = now
                self._state.last_activity_at = now
                return True
            if self._state.holder == owner:
                self._state.last_activity_at = now
                return True
            return False

    def release(self, owner: str, *, force: bool = False) -> tuple[bool, LeaseState]:
        with self._cond:
            if force or self._state.holder == owner:
                self._state.holder = None
                self._state.role = None
                self._state.acquired_at = None
                self._state.last_activity_at = None
                self._cond.notify_all()
                return True, self._snapshot_locked()
            return False, self._snapshot_locked()

    def status(self, owner: str | None = None) -> tuple[LeaseState, bool]:
        with self._cond:
            self._expire_if_stale_locked(time.time())
            st = self._snapshot_locked()
            preempted = bool(
                owner is not None
                and st.holder == owner
                and st.preempt_requested_by is not None
                and st.preempt_requested_by != owner
            )
            return st, preempted

    def _snapshot_locked(self) -> LeaseState:
        return LeaseState(
            holder=self._state.holder,
            role=self._state.role,
            acquired_at=self._state.acquired_at,
            last_activity_at=self._state.last_activity_at,
            preempt_requested_by=self._state.preempt_requested_by,
            preempt_requested_role=self._state.preempt_requested_role,
        )


CooperativeLease = LeaseManager
