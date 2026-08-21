
import sys

from mstar.profile.format import RequestProfile

_WIDTH = 60


def _human_bytes(n: int) -> str:
    """Render a byte count with a binary-prefixed, human-friendly unit."""
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"


def _ms(start: float, end: float) -> str:
    return f"{(end - start) * 1e3:8.1f} ms"


def _fmt_ms(seconds: float) -> str:
    """Milliseconds with 2 decimals under 10ms, 1 decimal otherwise."""
    ms = seconds * 1e3
    return f"{ms:.2f}" if ms < 10 else f"{ms:.1f}"


def _append_breakdown(
    lines: list[str],
    rule: str,
    title: str,
    stages: list[tuple[str, float | None]],
    extra: list[tuple[str, float]] | None = None,
) -> None:
    """Render an indented sub-block splitting one top-level stage into its parts.

    ``stages`` is an ordered list of ``(label, timestamp)``; consecutive pairs
    that are both present become a line. Unlike the main timeline these stamps
    are taken in program order on a single thread, so they need no re-sorting.

    Skipped entirely unless at least three stamps survive, since two would just
    restate the top-level line. ``extra`` holds already-computed durations that
    aren't checkpoints (e.g. time summed inside a loop), appended as-is.
    """
    present = [(label, ts) for label, ts in stages if ts is not None]
    if len(present) < 3:
        return

    lines.append(rule)
    lines.append(f" {title}:")
    for (a_label, a_ts), (b_label, b_ts) in zip(present, present[1:], strict=False):
        lines.append(f"   {a_label + ' → ' + b_label:<40} {_ms(a_ts, b_ts)}")
    for label, seconds in extra or ():
        lines.append(f"   {label:<40} {seconds * 1e3:8.1f} ms")


def _append_dispatch_breakdown(
    lines: list[str], prof: RequestProfile, rule: str
) -> None:
    """Split the timeline's "conductor ingest → first node" gap into its parts.

    That gap is the dispatch path: the conductor building forward-pass args and
    sending NewRequest, the message crossing to the worker, the input H2D copies
    being queued and completing, and the worker scheduling the batch. The
    segments here sum to that gap, which is the check that the stamps line up.

    Cross-process stamps are comparable because ``perf_counter`` is
    CLOCK_MONOTONIC, which is system-wide — the same assumption the
    ``conductor ingest`` checkpoint already relies on.
    """
    d = prof.dispatch
    if d is None:
        return
    # The first node execution closes the gap; without it the segments have no
    # endpoint to reconcile against.
    starts = [g.start_time for g in prof.graph_timings if g.start_time > 0.0]
    stages = [
        ("conductor ingest", prof.timing.conductor_ingest_time),
        ("args built", d.args_built_time),
        ("sent to worker", d.sent_time),
        ("worker received", d.worker_recv_time),
        ("h2d queued", d.h2d_queued_time),
        ("inputs ready", d.inputs_ready_time),
        ("batch scheduled", d.scheduled_time),
        ("first node exec", min(starts) if starts else None),
    ]
    _append_breakdown(
        lines, rule, "Dispatch breakdown (expands the first timeline gap)", stages
    )


def _append_node_ops(lines: list[str], ops: dict, indent: str) -> None:
    """Render a node execution's named sub-operation costs, largest first.

    These come from the same call sites as the NVTX ranges of the same names, so
    an nsys trace and this table describe the same spans.
    """
    if not ops:
        return
    lines.append(f"{indent}ops (CPU, ms — may overlap GPU, not additive):")
    for op in sorted(ops.values(), key=lambda o: o.total_time, reverse=True):
        lines.append(
            # Wide enough for the longest name in the taxonomy
            # ("worker.postprocess.completion_event_sync") so the count and
            # millisecond columns stay aligned.
            f"{indent}  {op.name:<42} n={op.count:<5}"
            f" {_fmt_ms(op.total_time):>8}  (max {_fmt_ms(op.max_time)})"
        )


def _append_execution_timeline(
    lines: list[str], prof: RequestProfile, rule: str
) -> None:
    """Render the worker-side execution timeline with the gaps called out.

    The graph-timings table above says how long each node ran; this says *when*,
    which is what turns "the conductor window was 47ms but the nodes only
    account for 39ms" into an attributed 8ms of orchestration. Each gap is one
    of: conductor dispatch, a cross-worker-graph handoff, or a walk transition
    round-tripping through the conductor process.

    Requires the absolute stamps on GraphTiming; silently skips when they are
    absent (0.0), so profiles from a worker that predates them still render.
    """
    spans = sorted(
        (g for g in prof.graph_timings if g.start_time > 0.0 and g.end_time > 0.0),
        key=lambda g: g.start_time,
    )
    if not spans:
        return

    t = prof.timing
    lines.append(rule)
    lines.append(" Execution timeline (gaps = orchestration):")

    # Wide enough for "gap: conductor ingest → <node>/<walk>" without pushing
    # the millisecond column out of alignment with the blocks above.
    label_w = 44
    prev_end = None
    prev_label = None
    # Anchor the head of the timeline to the conductor's ingest stamp so the
    # dispatch latency before the first node is attributed rather than hidden.
    if t.conductor_ingest_time is not None:
        prev_end = t.conductor_ingest_time
        prev_label = "conductor ingest"

    for gt in spans:
        label = f"{gt.node}/{gt.graph_walk}"
        if prev_end is not None:
            gap = gt.start_time - prev_end
            # Negative means genuine overlap (concurrent batches, speculation),
            # not a clock problem — label it so it is not read as a stall.
            tag = "gap" if gap >= 0 else "overlap"
            lines.append(
                f"   {tag + ': ' + prev_label + ' → ' + label:<{label_w}}"
                f" {abs(gap) * 1e3:8.1f} ms"
            )
        lines.append(
            f"   {'run: ' + label + (f' (x{gt.exec_count})' if gt.exec_count > 1 else ''):<{label_w}}"
            f" {_ms(gt.start_time, gt.end_time)}"
        )
        prev_end = gt.end_time
        prev_label = label

    if t.conductor_finish_time is not None and prev_end is not None:
        lines.append(
            f"   {'gap: ' + prev_label + ' → conductor done':<{label_w}}"
            f" {(t.conductor_finish_time - prev_end) * 1e3:8.1f} ms"
        )


def pretty_print_profile(prof: RequestProfile, filename=None):
    """Render a single request's profile.

    Writes to ``filename`` (appended) when given, otherwise to stdout. Stage
    timings are only shown for segments whose endpoints were both recorded, so
    any checkpoint that wasn't stamped is simply skipped rather than reported
    as zero.
    """
    lines: list[str] = []
    sep = "=" * _WIDTH
    rule = "-" * _WIDTH

    lines.append(sep)
    lines.append(f" Request profile: {prof.rid}")
    lines.append(sep)

    # ---- inputs / outputs -------------------------------------------------
    if prof.inputs:
        lines.append(" Inputs:")
        for info in prof.inputs:
            lines.append(
                f"   {info.modality:<12} x{info.count:<4} {_human_bytes(info.total_bytes):>10}"
            )
    if prof.outputs:
        lines.append(" Outputs:")
        for info in prof.outputs:
            lines.append(
                f"   {info.modality:<12} x{info.count:<4} {_human_bytes(info.total_bytes):>10}"
            )

    # ---- timeline ---------------------------------------------------------
    t = prof.timing
    # Ordered checkpoints; consecutive pairs that are both present become a
    # labelled stage. Missing checkpoints (e.g. conductor-side) collapse so the
    # surrounding stages still join up.
    checkpoints = [
        # Anchoring at asgi entry rather than recv makes ``total`` comparable to
        # the client's measured E2E: recv is stamped only once the handler calls
        # submit_request, i.e. after the body has been received, parsed, and the
        # uploads written to disk.
        ("asgi entry", t.asgi_entry_time),
        ("recv", t.recv_time),
        ("preprocess done", t.preprocess_finish_time),
        ("conductor ingest", t.conductor_ingest_time),
        ("first chunk", t.first_chunk_time),
        ("last chunk", t.last_chunk_time),
        ("conductor done", t.conductor_finish_time),
        ("finish", t.finish_time),
    ]
    # The sub-stages below are rendered as their own indented blocks rather than
    # folded into the main list, so the top-level timeline stays a stable short
    # summary regardless of whether the finer stamps are present.
    ingress_stages = [
        ("asgi entry", t.asgi_entry_time),
        ("handler (recv+parse)", t.handler_entry_time),
        ("files saved", t.files_saved_time),
        ("submit", t.recv_time),
    ]
    preprocess_stages = [
        ("recv", t.recv_time),
        ("dequeued", t.dequeue_time),
        ("media decoded", t.media_load_done),
        ("prompt tokenized", t.prompt_done),
        ("stored to shm", t.shm_store_done),
        ("preprocess done", t.preprocess_finish_time),
    ]
    present = [(label, ts) for label, ts in checkpoints if ts is not None]
    # Some checkpoints race — e.g. the api server's ``last chunk`` and the
    # conductor's ``done`` signal arrive in either order — so order segments by
    # the actual timestamp rather than the nominal sequence. This keeps every
    # segment non-negative and reflects what really happened.
    present.sort(key=lambda lt: lt[1])

    lines.append(rule)
    if len(present) >= 2:
        lines.append(" Timeline:")
        for (a_label, a_ts), (b_label, b_ts) in zip(present, present[1:], strict=False):
            lines.append(f"   {a_label + ' → ' + b_label:<40} {_ms(a_ts, b_ts)}")
        # Total spans the first to last recorded checkpoint.
        lines.append(f"   {'total':<40} {_ms(present[0][1], present[-1][1])}")
    else:
        lines.append(" Timeline: (no timing recorded)")

    # ---- ingress / preprocess breakdowns ----------------------------------
    # Splits "asgi entry -> recv" into body-receive+parse / upload write, and
    # "recv -> preprocess done" into queue wait / decode / tokenize / SHM store.
    _append_breakdown(lines, rule, "HTTP ingress breakdown", ingress_stages)
    _append_breakdown(
        lines,
        rule,
        "Preprocess breakdown",
        preprocess_stages,
        extra=(
            [("(of which Model.load_* calls)", t.media_decode_time)]
            if t.media_decode_time
            else None
        ),
    )

    # ---- per-node graph timings ------------------------------------------
    # Grouped by node with aligned columns so values stack and scan vertically.
    # Each cell is "<total over request> (<avg per exec>)".
    if prof.graph_timings:
        timings = sorted(prof.graph_timings, key=lambda g: (g.node, g.graph_walk))
        walk_w = min(max(len(g.graph_walk) for g in timings), 18)
        prefix_w = 5 + walk_w + 8  # indent + walk + " n=NNNN"

        def _cell(total: float, n: int) -> str:
            return f"  {_fmt_ms(total):>8} ({_fmt_ms(total / n):>7})"

        lines.append(rule)
        lines.append(" Graph timings (CPU, ms) — total over request (avg per exec):")
        lines.append(
            " " * prefix_w + "".join(f"{c:^20}" for c in ("all", "fwd", "pre", "post*"))
        )
        last_node = None
        for gt in timings:
            if gt.node != last_node:
                lines.append(f"   {gt.node}")
                last_node = gt.node
            n = max(gt.exec_count, 1)
            prefix = f"     {gt.graph_walk:<{walk_w}} n={gt.exec_count}"
            lines.append(
                f"{prefix:<{prefix_w}}"
                + _cell(gt.total_time, n)
                + _cell(gt.forward_time, n)
                + _cell(gt.preprocess_time, n)
                + _cell(gt.postprocess_time, n)
            )
            _append_node_ops(lines, gt.ops, "       ")
        _append_execution_timeline(lines, prof, rule)
        lines.append(
            "\n   * post overlaps the next step / another in-flight batch under"
        )
        lines.append(
            "     speculative scheduling, so it is not necessarily additive."
        )
        _append_dispatch_breakdown(lines, prof, rule)

    # ---- tensor transfer (rx / tx) ---------------------------------------
    if prof.rx_info or prof.tx_info:
        lines.append(rule)
        lines.append(" Tensor transfer   size / transport-time / count:")
        if prof.rx_info:
            lines.append("   rx (received over the wire), by source → dest:")
            last = None
            for rx in sorted(
                prof.rx_info, key=lambda r: (r.source_entity, r.dest_entity, r.edge_name)
            ):
                key = (rx.source_entity, rx.dest_entity)
                if key != last:
                    lines.append(f"     {rx.source_entity} → {rx.dest_entity}")
                    last = key
                lines.append(
                    f"       {rx.edge_name:<22} {_human_bytes(rx.num_bytes):>10}"
                    f"  {_fmt_ms(rx.time):>8} ms  (x{rx.count})"
                )
        if prof.tx_info:
            # No dest: the sender registers/writes data without knowing (a priori)
            # which worker reads it, and may register data that's never sent.
            lines.append("\n   tx (registered/written for send), by source:")
            last = None
            for tx in sorted(prof.tx_info, key=lambda t: (t.source_entity, t.edge_name)):
                if tx.source_entity != last:
                    lines.append(f"     {tx.source_entity}")
                    last = tx.source_entity
                lines.append(
                    f"       {tx.edge_name:<22} {_human_bytes(tx.num_bytes):>10}"
                    f"  {_fmt_ms(tx.time):>8} ms  (x{tx.count})"
                )
    lines.append(sep)

    text = "\n".join(lines) + "\n"

    if filename:
        with open(filename, "a") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
        sys.stdout.flush()
