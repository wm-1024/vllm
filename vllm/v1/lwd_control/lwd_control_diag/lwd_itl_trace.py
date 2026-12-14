# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""[itl-azy] per-step timing marks of one LWD engine thread.

What a client sees as ITL is the interval between two scheduling rounds. This
trace splits one interval into the phases that produce it, so a slow step can
be attributed from the log alone::

    round = gap + total
    total = poll + drain + pre + sched + exec + update + epi + tail + post
    exec  = native schedule tail + execute_model + wait for the model output

Marks land in one object per engine thread from three places:

- the engine step wrapper: ``in`` / ``after_poll`` / ``after_drain`` / ``out``;
- the cloud scheduler: ``sched_in`` ... ``sched_out`` and ``upd_in`` / ``upd_out``;
- the post-step hook: ``post_in`` / ``c2e_in`` / ``c2e_out`` / ``post_out``.

Exactly one line is logged per step, at the end of the post-step hook. It goes
through ``lwd_logger``: set ``VLLM_LWD_LOG_LEVEL=info`` to see it, otherwise the
line is not even formatted.

The engine side cannot see inside the worker process, so the MRV2 runner keeps a
second object of the same shape, :class:`LwdStepPhases`, and the worker logs it
as its own line. That line covers the host work of one step: request
bookkeeping, embedding injection, the model call, and the sampler.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from vllm.lwd_logger import lwd_logger

LWD_ITL_TAG = "[itl-azy]"

# (field, begin mark, end mark); a field whose marks are missing is left out,
# so the same shape covers the synchronous step and the batch-queue step.
_SPANS: tuple[tuple[str, str, str], ...] = (
    ("total", "in", "post_out"),
    ("poll", "in", "after_poll"),
    ("drain", "after_poll", "after_drain"),
    ("pre", "after_drain", "sched_in"),
    ("sched", "sched_in", "sched_out"),
    ("decode", "sched_in", "after_decode"),
    ("consumption", "after_decode", "after_consumption"),
    ("windows", "after_consumption", "after_windows"),
    ("dispatch", "after_windows", "after_dispatch"),
    ("sched_isolate", "after_windows", "native_in"),
    ("sched_native", "native_in", "native_out"),
    ("sched_reassemble", "native_out", "after_dispatch"),
    ("sched_epi", "after_dispatch", "sched_out"),
    ("exec", "sched_out", "upd_in"),
    ("update", "upd_in", "upd_out"),
    ("epi", "upd_out", "out"),
    ("tail", "out", "post_in"),
    ("post", "post_in", "post_out"),
    ("c2e", "c2e_in", "c2e_out"),
)


class LwdItlTrace:
    """Mark set shared by the participants of one engine thread's step."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.steps = 0
        self._marks: dict[str, float] = {}
        self._info: dict[str, object] = {}
        self._prev_in: float | None = None
        self._prev_out: float | None = None

    def begin(self) -> None:
        """Start a step: drop the previous step's marks and notes."""
        self._marks = {"in": time.monotonic()}
        self._info = {}
        self.steps += 1

    def mark(self, name: str) -> None:
        """Stamp one phase boundary of the current step."""
        self._marks[name] = time.monotonic()

    def note(self, name: str, value: object) -> None:
        """Attach a count or flag to the current step's line."""
        self._info[name] = value

    def reset(self) -> None:
        """Forget the current step (it produced no scheduling work)."""
        self._marks = {}
        self._info = {}

    def _ms(self, begin: str, end: str) -> float | None:
        start = self._marks.get(begin)
        stop = self._marks.get(end)
        if start is None or stop is None:
            return None
        return (stop - start) * 1000.0

    def emit(self) -> None:
        """Log the current step's one line and advance the round anchors."""
        start = self._marks.get("in")
        if start is None:
            return
        round_ms = None if self._prev_in is None else (start - self._prev_in) * 1000.0
        gap_ms = None if self._prev_out is None else (start - self._prev_out) * 1000.0
        self._prev_in = start
        stop = self._marks.get("post_out")
        if stop is not None:
            self._prev_out = stop
        if not lwd_logger.isEnabledFor(logging.INFO):
            return
        fields: list[str] = []
        if round_ms is not None:
            fields.append(f"round={round_ms:.3f}")
        if gap_ms is not None:
            fields.append(f"gap={gap_ms:.3f}")
        for name, begin_mark, end_mark in _SPANS:
            value = self._ms(begin_mark, end_mark)
            if value is not None:
                fields.append(f"{name}={value:.3f}")
        for name in sorted(self._info):
            fields.append(f"{name}={self._info[name]}")
        lwd_logger.info(
            "%s owner=%s step=%d %s",
            LWD_ITL_TAG,
            self.owner,
            self.steps,
            " ".join(fields),
        )


# Field order of a worker-side step line: the container first, then the parts
# inside it. Both a centralized runner and an LWD one fill these; LWD adds
# ``embeds`` because it prepares embeddings for the model.
_PHASE_ORDER: tuple[str, ...] = (
    "worker",
    "update_requests",
    "inputs",
    "embeds",
    "forward",
    "sample_tokens",
    "sample",
)


class LwdStepPhases:
    """Phase durations of one runner step, inside the worker process.

    Owned by the native model runner, so a centralized deployment and an LWD
    one report the same fields and can be compared line by line. The worker
    opens the record at the start of ``execute_model`` and logs it when
    ``sample_tokens`` returns.

    Phases:

    - ``round``: worker step to worker step; the step cadence a client sees as
      ITL when the engine runs back to back;
    - ``worker``: the whole ``execute_model`` call as the worker sees it;
    - ``update_requests``: request bookkeeping (connection resolution and
      host-stage alignment under LWD);
    - ``inputs``: input preparation (device buffers, attention metadata);
    - ``embeds``: ``prepare_inputs_embeds`` (LWD only: local embed, device
      copy, prompt window staging);
    - ``forward``: the model call itself (one graph launch in graph mode);
    - ``sample_tokens``: the sampler call as the worker sees it;
    - ``sample``: the runner's ``sample`` inside ``sample_tokens``.
    """

    def __init__(self) -> None:
        self.steps = 0
        self._active = False
        self._prev_begin: float | None = None
        self._round_ms: float | None = None
        self._ms: dict[str, float] = {}
        self._info: dict[str, object] = {}

    def begin(self) -> None:
        """Open a step: drop the previous step's phases and stamp the cadence."""
        now = time.monotonic()
        self._round_ms = (
            None if self._prev_begin is None else (now - self._prev_begin) * 1000.0
        )
        self._prev_begin = now
        self._ms = {}
        self._info = {}
        self._active = True
        self.steps += 1

    @staticmethod
    def stamp() -> float:
        return time.monotonic()

    def lap(self, name: str, started: float) -> None:
        """Add the time since ``started`` to phase ``name``."""
        if not self._active:
            return
        spent = (time.monotonic() - started) * 1000.0
        self._ms[name] = self._ms.get(name, 0.0) + spent

    def note(self, name: str, value: object) -> None:
        """Attach a count or flag to the current step's line."""
        if not self._active:
            return
        self._info[name] = value

    def emit(self, owner: str) -> None:
        """Log one line for the current step, if one is open."""
        if not self._active:
            return
        self._active = False
        if not lwd_logger.isEnabledFor(logging.INFO):
            return
        fields: list[str] = []
        if self._round_ms is not None:
            fields.append(f"round={self._round_ms:.3f}")
        for name in _PHASE_ORDER:
            if name in self._ms:
                fields.append(f"{name}={self._ms[name]:.3f}")
        for name in sorted(self._ms.keys() - set(_PHASE_ORDER)):
            fields.append(f"{name}={self._ms[name]:.3f}")
        # Whatever the container holds that the named phases do not.
        worker = self._ms.get("worker")
        if worker is not None:
            known = sum(
                self._ms.get(name, 0.0)
                for name in ("update_requests", "inputs", "embeds", "forward")
            )
            fields.append(f"prepare_other={max(worker - known, 0.0):.3f}")
        for name in sorted(self._info):
            fields.append(f"{name}={self._info[name]}")
        lwd_logger.info(
            "%s owner=%s step=%d %s",
            LWD_ITL_TAG,
            owner,
            self.steps,
            " ".join(fields),
        )


EMBED_TRACE_TAG = "[embed-azy]"

# Emit order of the embedding sub-phases: containers first, then their parts.
_EMBED_ORDER: tuple[str, ...] = (
    "total",
    "plan",
    "clone",
    "embed",
    "copy",
    "stage",
    "harvest",
    "h2d",
    "broadcast",
    "lookahead",
    "inject",
    "hash",
)

INJ_TRACE_TAG = "[inj-azy]"

# Emit order of the window injection sub-phases.
_INJ_ORDER: tuple[str, ...] = (
    "total",
    "copy",
    "event",
    "extras",
    "hash_decode",
    "hash_add",
    "engram_decode",
    "engram_add",
    "write_hashes",
)


class LwdEmbedTrace:
    """Sub-phase timing of one step's embedding injection (LWD cloud only).

    ``LwdStepPhases`` reports ``embeds`` as a single number. This record splits
    that number so a slow prefill step can be attributed: prompt planning, the
    local embedding lookup, the device copies, and inside the prompt window
    staging the H2D copy, the TP broadcast and the look-ahead broadcast.

    One record is reused per step, owned by the input assembler and reset each
    time the model state enters ``prepare_inputs_embeds``. It logs a single
    ``[embed-azy]`` line and does nothing unless ``VLLM_LWD_LOG_LEVEL=info``.
    """

    def __init__(
        self,
        tag: str = EMBED_TRACE_TAG,
        order: tuple[str, ...] = _EMBED_ORDER,
    ) -> None:
        self._tag = tag
        self._order = order
        self._enabled = False
        self._ms: dict[str, float] = {}
        self._info: dict[str, object] = {}

    def reset(self, allow: bool = True) -> None:
        """Start a new step; ``allow`` lets the caller keep one rank quiet."""
        self._enabled = allow and lwd_logger.isEnabledFor(logging.INFO)
        self._ms = {}
        self._info = {}

    def lap(self, name: str, started: float) -> None:
        """Add the time since ``started`` to phase ``name``."""
        if not self._enabled:
            return
        spent = (time.monotonic() - started) * 1000.0
        self._ms[name] = self._ms.get(name, 0.0) + spent

    def note(self, name: str, value: object) -> None:
        if self._enabled:
            self._info[name] = value

    @property
    def enabled(self) -> bool:
        return self._enabled

    def emit(self) -> None:
        if not self._enabled or not self._ms:
            return
        fields = [
            f"{name}={self._ms[name]:.3f}"
            for name in self._order
            if name in self._ms
        ]
        rest = self._ms.keys() - set(self._order)
        fields.extend(f"{name}={self._ms[name]:.3f}" for name in sorted(rest))
        fields.extend(f"{name}={self._info[name]}" for name in sorted(self._info))
        lwd_logger.info("%s %s", self._tag, " ".join(fields))


class LwdInjTrace(LwdEmbedTrace):
    """Sub-phase timing of one step's window injection (LWD cloud only).

    ``inject`` in :class:`LwdEmbedTrace` is one number. This record splits it
    into the window row copy, the buffer event bookkeeping, and the hash/Engram
    handling of the tail segments, so the heavy part of a prefill step shows.
    """

    def __init__(self) -> None:
        super().__init__(tag=INJ_TRACE_TAG, order=_INJ_ORDER)


_Method = TypeVar("_Method", bound=Callable[..., Any])


def lwd_step_phase(name: str) -> Callable[[_Method], _Method]:
    """Time one method into the ``lwd_itl`` phases of its host object.

    The host object must expose ``lwd_itl``; the MRV2 runner and its model
    state do. Without it the wrapper is a no-op, so the same class definition
    still serves a runner that never initializes the LWD state.
    """

    def wrap(fn: _Method) -> _Method:
        @functools.wraps(fn)
        def timed(self: Any, *args: Any, **kwargs: Any) -> Any:
            phases = getattr(self, "lwd_itl", None)
            if phases is None:
                return fn(self, *args, **kwargs)
            started = phases.stamp()
            try:
                return fn(self, *args, **kwargs)
            finally:
                phases.lap(name, started)

        return timed  # type: ignore[return-value]

    return wrap

