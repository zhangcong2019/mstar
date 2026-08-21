"""The profiler's dispatch breakdown and per-operation tables must reconcile
with the numbers already printed above them, and must stay silent on profiles
that don't carry the new stamps.

The dispatch block claims to expand the execution timeline's first gap. If its
segments don't sum to that gap, the block is worse than useless: it looks like
an attribution of the largest gap in a pi05 request while actually describing
something else. Same for op accumulation across a repeated step (a 10-iteration
denoise walk) — counts and totals must add while max stays a max, or a slow
single iteration disappears into an average.
"""

import re

from mstar.profile.display import (
    _append_breakdown,
    _append_dispatch_breakdown,
    _append_node_ops,
    pretty_print_profile,
)
from mstar.profile.format import (
    DispatchTiming,
    GraphTiming,
    OpTiming,
    RequestProfile,
    RequestTiming,
)
from mstar.profile.worker import ExecTimings, WorkerProfileInfo, bind_op_recorder, record_op

# Stamps in program order, spaced so every segment is distinct at 0.1ms
# rendering precision. Absolute base is arbitrary (perf_counter has no epoch).
_T0 = 1000.0
_INGEST = _T0
_ARGS_BUILT = _T0 + 0.0004
_SENT = _T0 + 0.0011
_WORKER_RECV = _T0 + 0.0019
_H2D_QUEUED = _T0 + 0.0024
_INPUTS_READY = _T0 + 0.0033
_SCHEDULED = _T0 + 0.0038
_NODE_START = _T0 + 0.0043
_NODE_END = _T0 + 0.0113


def _profile(*, ops=None, dispatch=None) -> RequestProfile:
    return RequestProfile(
        rid="rid-1",
        timing=RequestTiming(conductor_ingest_time=_INGEST),
        dispatch=dispatch if dispatch is not None else DispatchTiming(
            args_built_time=_ARGS_BUILT,
            sent_time=_SENT,
            worker_recv_time=_WORKER_RECV,
            h2d_queued_time=_H2D_QUEUED,
            inputs_ready_time=_INPUTS_READY,
            scheduled_time=_SCHEDULED,
        ),
        graph_timings=[
            GraphTiming(
                node="vit_encoder", graph_walk="prefill", exec_count=1,
                total_time=_NODE_END - _NODE_START, forward_time=0.005,
                preprocess_time=0.001, postprocess_time=0.001,
                start_time=_NODE_START, end_time=_NODE_END,
                ops=ops or {},
            ),
        ],
    )


def _segment_ms(lines: list[str]) -> list[float]:
    """The millisecond values of a rendered breakdown's segment lines."""
    out = []
    for line in lines:
        m = re.search(r"→.*?([0-9]+\.[0-9]+) ms$", line)
        if m:
            out.append(float(m.group(1)))
    return out


def test_dispatch_segments_sum_to_the_first_timeline_gap():
    lines: list[str] = []
    _append_dispatch_breakdown(lines, _profile(), "-" * 10)

    segments = _segment_ms(lines)
    assert len(segments) == 7, lines  # 8 stamps -> 7 segments
    gap_ms = (_NODE_START - _INGEST) * 1e3
    # Rendered at 0.1ms, so allow the accumulated rounding of 7 segments.
    assert abs(sum(segments) - gap_ms) < 0.05, (segments, gap_ms)


def test_dispatch_block_is_skipped_without_stamps():
    """Old profiles (worker predating these stamps) must render unchanged."""
    lines: list[str] = []
    _append_dispatch_breakdown(lines, _profile(dispatch=DispatchTiming()), "-" * 10)
    assert lines == []

    # Two surviving stamps only restate the top-level gap, so still nothing.
    lines = []
    _append_breakdown(lines, "-" * 10, "T", [("a", 1.0), ("b", None), ("c", 2.0)])
    assert lines == []


def test_dispatch_block_survives_a_partial_worker_report():
    """A worker that reported some stamps but not all still renders, joining
    across the missing ones rather than dropping the block."""
    lines: list[str] = []
    _append_dispatch_breakdown(
        lines,
        _profile(dispatch=DispatchTiming(sent_time=_SENT, scheduled_time=_SCHEDULED)),
        "-" * 10,
    )
    segments = _segment_ms(lines)
    assert len(segments) == 3  # ingest -> sent -> scheduled -> first node
    assert abs(sum(segments) - (_NODE_START - _INGEST) * 1e3) < 0.05


def test_op_timing_accumulates_counts_and_totals_but_maxes_max():
    a = OpTiming(name="cg.replay")
    for seconds in (0.001, 0.004, 0.002):
        a.update(seconds)
    assert (a.count, a.max_time) == (3, 0.004)
    assert abs(a.total_time - 0.007) < 1e-12

    b = OpTiming(name="cg.replay", count=2, total_time=0.003, max_time=0.009)
    merged = a + b
    assert merged.count == 5
    assert abs(merged.total_time - 0.010) < 1e-12
    assert merged.max_time == 0.009  # not summed, not averaged


def test_graph_timing_add_merges_ops_per_name():
    """A repeated walk (e.g. 10 denoise steps) folds into one row, and its ops
    must fold with it instead of the last execution's overwriting the rest."""
    def gt(replay: float, plan: float | None) -> GraphTiming:
        ops = {"cg.replay": OpTiming("cg.replay", 1, replay, replay)}
        if plan is not None:
            ops["cache.plan_attention"] = OpTiming("cache.plan_attention", 1, plan, plan)
        return GraphTiming(
            node="LLM", graph_walk="action_gen", exec_count=1,
            total_time=0.01, forward_time=0.008,
            preprocess_time=0.001, postprocess_time=0.001,
            start_time=100.0, end_time=100.01, ops=ops,
        )

    merged = gt(0.002, 0.001) + gt(0.005, None)
    assert merged.ops["cg.replay"].count == 2
    assert abs(merged.ops["cg.replay"].total_time - 0.007) < 1e-12
    assert merged.ops["cg.replay"].max_time == 0.005
    # Present in only one of the two: carried over, not dropped.
    assert merged.ops["cache.plan_attention"].count == 1


def test_record_op_is_inert_until_a_recorder_is_bound():
    """The gate: with profiling off nothing is recorded and no clock is read."""
    timings = ExecTimings(start=1.0)
    with record_op("cache.plan_attention"):
        pass
    assert timings.ops == {}

    with bind_op_recorder(timings):
        with record_op("cache.plan_attention"):
            pass
    assert timings.ops["cache.plan_attention"].count == 1

    # Binding is scoped: recording stops when the block exits.
    with record_op("cache.plan_attention"):
        pass
    assert timings.ops["cache.plan_attention"].count == 1

    # bind_op_recorder(None) is the "profiling off" call and must not raise.
    with bind_op_recorder(None):
        with record_op("cg.replay"):
            pass
    assert "cg.replay" not in timings.ops


def test_ops_reach_the_profile_per_request_without_sharing_state():
    """register_end copies the batch's ops to every request in it; accumulating
    for one request must not mutate another's row."""
    info = WorkerProfileInfo()
    timings = ExecTimings(start=100.0, fwd_start=100.001, fwd_end=100.009)
    timings.record_op("cg.replay", 0.004)
    info.register_end("LLM", "action_gen", ["a", "b"], timings, end_time=100.01)

    # Second execution of the same walk, but only request "a" is in the batch.
    again = ExecTimings(start=100.02, fwd_start=100.021, fwd_end=100.029)
    again.record_op("cg.replay", 0.006)
    info.register_end("LLM", "action_gen", ["a"], again, end_time=100.03)

    a = info.per_rid_graph_timings["a"][("LLM", "action_gen")]
    b = info.per_rid_graph_timings["b"][("LLM", "action_gen")]
    assert a.ops["cg.replay"].count == 2
    assert b.ops["cg.replay"].count == 1  # untouched by a's second execution
    assert b.ops["cg.replay"].max_time == 0.004


def test_worker_dispatch_stamps_are_first_touch():
    """Later walks re-enter the scheduling path; the initial dispatch wins."""
    info = WorkerProfileInfo()
    info.stamp_dispatch("a", "worker_recv_time")
    first = info.get_dispatch("a").worker_recv_time
    info.stamp_dispatch("a", "worker_recv_time")
    assert info.get_dispatch("a").worker_recv_time == first

    # Unknown rid yields an empty record rather than raising.
    assert info.get_dispatch("nope").worker_recv_time is None
    info.pop_request("a")
    assert info.get_dispatch("a").worker_recv_time is None


def test_dispatch_merge_keeps_the_earliest_reporter():
    d = DispatchTiming(sent_time=_SENT)
    d.merge_from(DispatchTiming(sent_time=_SENT + 1.0, worker_recv_time=_WORKER_RECV))
    assert d.sent_time == _SENT  # not overwritten
    assert d.worker_recv_time == _WORKER_RECV  # filled in


def test_node_ops_render_largest_first_and_skip_when_empty():
    lines: list[str] = []
    _append_node_ops(lines, {}, "  ")
    assert lines == []

    ops = {
        "cg.replay": OpTiming("cg.replay", 10, 0.002, 0.0004),
        "cache.plan_attention": OpTiming("cache.plan_attention", 10, 0.011, 0.003),
    }
    _append_node_ops(lines, ops, "  ")
    body = [line for line in lines if "n=" in line]
    assert "cache.plan_attention" in body[0]
    assert "cg.replay" in body[1]
    assert "n=10" in body[0]


def test_full_render_includes_both_new_blocks(tmp_path):
    ops = {"cache.plan_attention": OpTiming("cache.plan_attention", 1, 0.0021, 0.0021)}
    out = tmp_path / "prof.txt"
    pretty_print_profile(_profile(ops=ops), filename=str(out))
    text = out.read_text()
    assert "Dispatch breakdown" in text
    assert "cache.plan_attention" in text
    # The block it expands must still be there to reconcile against.
    assert "gap: conductor ingest → vit_encoder/prefill" in text
