
from dataclasses import dataclass, field


@dataclass
class InputInfo:
    modality: str
    count: int
    total_bytes: int


@dataclass
class OutputInfo:
    modality: str
    count: int
    total_bytes: int


@dataclass
class TxInfo:
    edge_name: str
    source_entity: str
    count: int = 0
    num_bytes: int = 0
    time: float = 0.0 # seconds

    def update(self, num_bytes: int, time: float, count_increment: int=1):
        self.count += count_increment
        self.num_bytes += num_bytes
        self.time += time

@dataclass
class RxInfo:
    edge_name: str
    source_entity: str
    dest_entity: str
    count: int = 0
    num_bytes: int = 0
    time: float = 0.0 # seconds

    def update(self, num_bytes: int, time: float, count_increment: int=1):
        self.count += count_increment
        self.num_bytes += num_bytes
        self.time += time


@dataclass
class OpTiming:
    """One named operation's cost inside a node execution.

    Populated at the call sites that already carry NVTX ranges (the names match
    those ranges verbatim, e.g. ``cache.plan_attention`` / ``cg.replay``), so
    the profiler and an nsys trace share one taxonomy. These are CPU wall
    spans that can overlap GPU execution, so they do **not** sum into
    :class:`GraphTiming`'s ``total_time`` — ``max_time`` is kept because a
    repeated op's worst iteration is usually the interesting one.
    """
    name: str
    count: int = 0
    total_time: float = 0.0  # seconds
    max_time: float = 0.0  # seconds

    def update(self, seconds: float) -> None:
        self.count += 1
        self.total_time += seconds
        self.max_time = max(self.max_time, seconds)

    def __add__(self, other: "OpTiming") -> "OpTiming":
        assert self.name == other.name
        return OpTiming(
            name=self.name,
            count=self.count + other.count,
            total_time=self.total_time + other.total_time,
            max_time=max(self.max_time, other.max_time),
        )


@dataclass
class GraphTiming:
    node: str
    graph_walk: str
    exec_count: int
    total_time: float # seconds
    forward_time: float # actually from fwd start to end of postprocess
    preprocess_time: float # preprocess + prepare_inputs
    postprocess_time: float # CPU-level postprocess (minus async overlap)
    # Absolute CLOCK_MONOTONIC bounds of this (node, walk)'s executions for the
    # request: earliest start and latest end. The durations above say how long
    # each node ran but not *when*, so the gaps between nodes — conductor
    # dispatch, the cross-worker-graph handoff, the walk-transition round trip —
    # are invisible without these. Comparable against the api-server and
    # conductor stamps in RequestTiming because perf_counter is CLOCK_MONOTONIC
    # (system-wide) on Linux; that cross-process comparison is already relied on
    # for conductor_ingest_time / conductor_finish_time.
    # 0.0 means "not stamped" (pre-existing profiles / engines that never ran a
    # forward), and display skips those rather than plotting them at the epoch.
    start_time: float = 0.0
    end_time: float = 0.0
    # name -> OpTiming for the operations timed inside this (node, walk)'s
    # executions. Empty when profiling is off or the engine timed nothing.
    ops: dict[str, OpTiming] = field(default_factory=dict)

    def __add__(self, other: "GraphTiming"):
        assert self.node == other.node and self.graph_walk == other.graph_walk
        # Durations accumulate; absolute bounds take the union. A repeated step
        # (AR decode, a multi-iteration Loop) must report the span from its
        # first start to its last end, not the sum of its endpoints.
        starts = [t for t in (self.start_time, other.start_time) if t > 0.0]
        ends = [t for t in (self.end_time, other.end_time) if t > 0.0]
        ops = dict(self.ops)
        for name, op in other.ops.items():
            ops[name] = ops[name] + op if name in ops else op
        return GraphTiming(
            node=self.node,
            graph_walk=self.graph_walk,
            exec_count=self.exec_count + other.exec_count,
            total_time=self.total_time + other.total_time,
            forward_time=self.forward_time + other.forward_time,
            preprocess_time=self.preprocess_time + other.preprocess_time,
            postprocess_time=self.postprocess_time + other.postprocess_time,
            start_time=min(starts) if starts else 0.0,
            end_time=max(ends) if ends else 0.0,
            ops=ops,
        )


@dataclass
class RequestTiming:
    # --- HTTP ingress (uvicorn event loop) ---
    # Everything before ``recv_time``, which is stamped only once the handler
    # calls submit_request. Without these the profile silently starts several ms
    # after the client's clock did, so ``total`` undershot the measured E2E.
    #
    # asgi_entry_time is taken in raw ASGI middleware, i.e. before the request
    # body is read and before FastAPI resolves the Form/File dependencies.
    # handler_entry_time is the first line of the handler, i.e. after the
    # multipart body has been fully received and parsed -- that parse happens
    # during dependency resolution, so the span between these two cannot be
    # split any further from inside the handler.
    asgi_entry_time: float | None = None
    handler_entry_time: float | None = None
    files_saved_time: float | None = None  # uploads written to upload_dir
    recv_time: float | None = None # all are time.perf_counter
    # --- preprocess sub-stages (data worker thread) ---
    # These sit between recv_time and preprocess_finish_time and split that
    # span into queue-wait / media decode / tokenize / SHM store.
    dequeue_time: float | None = None
    media_load_done: float | None = None
    prompt_done: float | None = None
    shm_store_done: float | None = None
    preprocess_finish_time: float | None = None
    conductor_ingest_time: float | None = None
    first_chunk_time: float | None = None
    last_chunk_time: float | None = None
    conductor_finish_time: float | None = None
    finish_time: float | None = None
    # Summed wall-clock inside Model.load_* across all input files. Not a
    # checkpoint — it is a subset of (dequeue_time -> media_load_done), broken
    # out because a single file loop cannot be split by checkpoints alone.
    media_decode_time: float = 0.0


@dataclass
class DispatchTiming:
    """Checkpoints along the dispatch path, i.e. inside the timeline's first gap.

    The execution timeline shows ``conductor ingest -> <first node>`` as a
    single unlabelled gap; on pi05 that is the largest gap in the request and
    spans four processes' worth of work (conductor request construction, the
    zmq hop, the worker's request registration, the input H2D copies, and
    scheduling). These stamps split it.

    All are ``time.perf_counter()`` and cross-process comparable — the same
    CLOCK_MONOTONIC assumption ``conductor_ingest_time`` already relies on.
    ``None`` means "not stamped", so old profiles and non-profiling paths
    render as before instead of plotting at the epoch.

    The worker-side stamps are **first-touch only**: later graph walks reuse
    the request's already-registered inputs, so overwriting them would report
    the last walk's transition rather than the initial dispatch.
    """
    # --- conductor (mstar/conductor/conductor.py::_do_ingest_request) ---
    args_built_time: float | None = None  # partition states + initial fwd args ready
    sent_time: float | None = None  # last NewRequest handed to the communicator
    # --- worker ---
    worker_recv_time: float | None = None  # top of _add_new_request
    h2d_queued_time: float | None = None  # input arena reads queued on the h2d stream
    inputs_ready_time: float | None = None  # h2d events observed complete
    scheduled_time: float | None = None  # batch built, about to be submitted to the GPU thread

    def merge_from(self, other: "DispatchTiming") -> None:
        """Fill unset fields from ``other``; already-set fields win.

        The conductor merges each worker's report as it arrives, and a worker
        reports on every walk completion. First writer wins so the initial
        dispatch is what survives.
        """
        for f in (
            "args_built_time", "sent_time", "worker_recv_time",
            "h2d_queued_time", "inputs_ready_time", "scheduled_time",
        ):
            if getattr(self, f) is None:
                setattr(self, f, getattr(other, f))


@dataclass
class RequestProfile:
    rid: str
    timing: RequestTiming = field(default_factory=RequestTiming)
    dispatch: DispatchTiming = field(default_factory=DispatchTiming)
    graph_timings: list[GraphTiming] = field(default_factory=list)
    rx_info: list[RxInfo] = field(default_factory=list)
    tx_info: list[TxInfo] = field(default_factory=list)
    inputs: list[InputInfo] = field(default_factory=list)
    outputs: list[OutputInfo] = field(default_factory=list)
