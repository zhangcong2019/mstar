
import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

from mstar.profile.format import DispatchTiming, GraphTiming, OpTiming

# (node, graph_walk) -> accumulated GraphTiming for a single request
GraphTimings = dict[tuple[str, str], GraphTiming]


@dataclass
class ExecTimings:
    """Per-node-execution timing for one batch. The dicts are keyed by
    request_id (a batch executes the same node/walk for several requests at
    once); all values are ``time.perf_counter()`` seconds."""
    start: float | None = None
    # Forward timing is batch-level, not per-request: with async GPU execution a
    # CPU perf_counter measures the launch/enqueue span of the whole forward
    # region, and a batched launch has no per-request boundary to attribute it
    # to. ``fwd_end`` is only set for sequential / max-batch-size paths.
    fwd_start: float | None = None
    fwd_end: float | None = None
    # Named sub-operation costs for this batch, filled by ``record_op`` at the
    # call sites that already carry NVTX ranges. Batch-level for the same
    # reason forward timing is: an op like ``cache.plan_attention`` runs once
    # for the whole batch and has no per-request boundary.
    ops: dict[str, OpTiming] = field(default_factory=dict)

    def record_op(self, name: str, seconds: float) -> None:
        op = self.ops.get(name)
        if op is None:
            op = self.ops[name] = OpTiming(name=name)
        op.update(seconds)

    def update(self, other: "ExecTimings"):
        # Merge sub-batch forward windows (execute_with_max_batch_size) into one
        # span covering the whole batch: earliest launch to latest return.
        if other.start is not None:
            self.start = (
                other.start if self.start is None
                else min(self.start, other.start)
            )
        if other.fwd_start is not None:
            self.fwd_start = (
                other.fwd_start if self.fwd_start is None
                else min(self.fwd_start, other.fwd_start)
            )
        if other.fwd_end is not None:
            self.fwd_end = (
                other.fwd_end if self.fwd_end is None
                else max(self.fwd_end, other.fwd_end)
            )
        for name, op in other.ops.items():
            self.ops[name] = self.ops[name] + op if name in self.ops else op


# The batch currently executing on this thread, or None when profiling is off /
# no batch is bound. A ContextVar (not a plain global) so the GPU thread, the
# plan_executor thread and the main loop cannot clobber each other's binding.
#
# NOTE: a ContextVar does NOT propagate into a ThreadPoolExecutor worker, so any
# off-thread work that should be attributed (e.g. pre_plan's plan_attention on
# the plan_executor thread) has to call ``bind_op_recorder`` itself.
_op_recorder: contextvars.ContextVar[ExecTimings | None] = contextvars.ContextVar(
    "mstar_op_recorder", default=None
)


@contextmanager
def bind_op_recorder(timings: "ExecTimings | None") -> Iterator[None]:
    """Attribute ``record_op`` calls on this thread to ``timings``.

    Pass ``None`` (i.e. when profiling is off) to leave the recorder unbound,
    which makes every ``record_op`` below a no-op — that is the gate, so
    callers don't each need their own ``enable_prof`` check.
    """
    if timings is None:
        yield
        return
    token = _op_recorder.set(timings)
    try:
        yield
    finally:
        _op_recorder.reset(token)


def op_start() -> float | None:
    """Open a manual op timing; returns None when no recorder is bound.

    Pairs with :func:`op_end`. Use this at sites already shaped as
    ``range_push(...) / try / finally: range_pop(...)`` so the timing follows
    the same idiom instead of forcing the body to be re-indented under a
    ``with``. Prefer :func:`record_op` for new code.
    """
    return time.perf_counter() if _op_recorder.get() is not None else None


def op_end(name: str, started: float | None) -> None:
    """Close a manual op timing opened by :func:`op_start` (no-op if None)."""
    if started is None:
        return
    timings = _op_recorder.get()
    if timings is not None:
        timings.record_op(name, time.perf_counter() - started)


class OpChain:
    """Stamps a chain of back-to-back stages, one ``mark`` per boundary.

    For code shaped as a sequence of adjoining NVTX ranges (``range_pop`` then
    immediately ``range_push`` the next stage) — where wrapping each stage in
    its own ``with`` would mean re-indenting the whole function — construct once
    at the top and call ``mark(name)`` where each stage ends:

        chain = OpChain()
        do_first_thing()
        chain.mark("worker.postprocess.first_thing")
        do_second_thing()
        chain.mark("worker.postprocess.second_thing")

    Free when profiling is off: every stamp collapses to a ContextVar read.
    Bailing out early (an intervening ``return``) simply drops the unfinished
    stage rather than misattributing it.
    """

    __slots__ = ("_t",)

    def __init__(self) -> None:
        self._t = op_start()

    def mark(self, name: str) -> None:
        op_end(name, self._t)
        self._t = op_start()


@contextmanager
def record_op(name: str) -> Iterator[None]:
    """Time a named operation into the bound batch, if any.

    Cheap and safe to leave in hot paths: with no recorder bound this is one
    ContextVar read and no clock call. ``name`` should match the operation's
    existing NVTX range so the profiler and nsys traces agree.
    """
    timings = _op_recorder.get()
    if timings is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings.record_op(name, time.perf_counter() - t0)


@dataclass
class WorkerProfileInfo:
    """Accumulates per-request graph timings on a worker.

    Every executed batch is recorded once, at postprocess time, via
    ``register_end`` — by then the batch's :class:`ExecTimings` carries
    ``start`` / ``fwd_start`` (stamped by the engine at the GPU-launch boundary)
    and ``fwd_end`` (stamped by the worker after the GPU completion event). All
    the data lives on the batch's ``ExecTimings`` (passed in by the caller), so
    no per-batch state has to be carried across the pipeline here; speculative
    and fallthrough batches alike flow through ``_postprocess_batch`` once and
    are recorded there.

    Timings accumulate per request and per ``(node, graph_walk)`` so repeated
    steps for a request (e.g. decode) sum into one entry with ``exec_count``.
    """
    # request_id -> {(node, graph_walk) -> accumulated GraphTiming}
    per_rid_graph_timings: dict[str, GraphTimings] = field(default_factory=dict)
    # request_id -> worker-side dispatch checkpoints (first touch wins)
    per_rid_dispatch: dict[str, DispatchTiming] = field(default_factory=dict)

    def stamp_dispatch(self, rid: str, field_name: str) -> None:
        """Record a dispatch checkpoint for ``rid``, unless already stamped.

        First-touch semantics: every graph walk re-enters the scheduling path,
        but only the initial dispatch belongs in the first timeline gap.
        """
        dispatch = self.per_rid_dispatch.setdefault(rid, DispatchTiming())
        if getattr(dispatch, field_name) is None:
            setattr(dispatch, field_name, time.perf_counter())

    def get_dispatch(self, rid: str) -> DispatchTiming:
        return self.per_rid_dispatch.get(rid, DispatchTiming())

    def register_end(
        self,
        node: str,
        walk: str,
        rids: list[str],
        timings: ExecTimings,
        end_time: float | None = None,
    ):
        """Emit a per-request GraphTiming for every request in a finished batch.

        ``timings`` is the batch's :class:`ExecTimings`; ``end_time`` defaults to
        now (the postprocess point). Forward timing is batch-level and shared
        across the batch's requests; the bracket bounds are used as fallbacks if
        a stamp is missing.
        """
        if timings.start is None:
            # Engine never stamped this batch (e.g. a path that ran no forward);
            # nothing meaningful to record.
            return
        if end_time is None:
            end_time = time.perf_counter()

        start = timings.start
        fwd_start = timings.fwd_start if timings.fwd_start is not None else start
        fwd_end = timings.fwd_end if timings.fwd_end is not None else end_time
        for rid in rids:
            timing = GraphTiming(
                node=node,
                graph_walk=walk,
                exec_count=1,
                total_time=end_time - start,
                forward_time=fwd_end - fwd_start,
                preprocess_time=fwd_start - start,
                postprocess_time=end_time - fwd_end,
                # Keep the absolute bounds, not just the durations: the gaps
                # *between* node executions (conductor dispatch, walk
                # transitions) are only recoverable from these.
                start_time=start,
                end_time=end_time,
                # Batch-level, so every request in the batch is charged the
                # same op costs — same convention as forward_time above.
                # Copied per rid so accumulation for one request can never
                # mutate another's entry.
                ops={
                    name: OpTiming(name, op.count, op.total_time, op.max_time)
                    for name, op in timings.ops.items()
                },
            )
            rid_timings = self.per_rid_graph_timings.setdefault(rid, {})
            if (node, walk) in rid_timings:
                rid_timings[(node, walk)] += timing
            else:
                rid_timings[(node, walk)] = timing

    def pop_request(self, rid: str) -> GraphTimings:
        """Drop and return a request's accumulated timings (called on removal)."""
        self.per_rid_dispatch.pop(rid, None)
        return self.per_rid_graph_timings.pop(rid, {})
