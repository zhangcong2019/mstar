from dataclasses import dataclass, field

from mstar.graph.base import GraphEdge
from mstar.graph.loop_indices import NestedLoopIndices
from mstar.profile.format import DispatchTiming, InputInfo, RxInfo, TxInfo
from mstar.profile.worker import GraphTimings


@dataclass
class ResultChunk:
    """One chunk of generated output for a request."""
    request_id: str
    modality: str  # "text" | "image" | "audio" | "video"
    data: bytes  # raw payload (text encoded as utf-8)
    metadata: dict = field(default_factory=dict)


@dataclass
class ResultTensors:
    request_id: str
    modality: str
    graph_edge: GraphEdge
    loop_indices: NestedLoopIndices
    metadata: dict = field(default_factory=dict)


@dataclass
class RequestComplete:
    """Signals that a request has finished processing."""
    request_id: str
    # Maps output signal name to its final forward pass number.
    # The API server waits until all entries are received before
    # completing the request.
    final_outputs: dict[str, NestedLoopIndices]
    conductor_ingest_time: float
    conductor_finish_time: float
    graph_timings: GraphTimings = field(default_factory=dict)
    # Conductor + worker dispatch checkpoints, splitting the timeline's
    # "conductor ingest -> first node" gap.
    dispatch_timing: DispatchTiming = field(default_factory=DispatchTiming)
    rx_info: list[RxInfo] = field(default_factory=list)
    tx_info: list[TxInfo] = field(default_factory=list)


@dataclass
class APIServerMessage:
    """Envelope for messages received by the API server."""
    message_type: str  # "result_tensors" | "request_complete" | "setup_done"
    body: ResultTensors | RequestComplete | None = None  # None for setup_done message


@dataclass
class DataWorkerProfile:
    """Profiling reported by the API-server data worker at preprocess finish:
    the timestamp at which the request was handed to the conductor and the
    per-modality sizes of the raw inputs. (The data worker's tx/rx are read
    directly from its tensor manager at request completion, not via this.)

    The intermediate stamps split the preprocess span into its stages. They are
    all taken on the preprocess thread with the same clock as
    ``preprocess_finish_time``, so ``recv_time -> dequeue_time`` isolates the
    queue wait (the worker's 1ms idle poll) from the actual decode work that
    follows it.
    """
    request_id: str
    preprocess_finish_time: float | None = None  # time.perf_counter
    dequeue_time: float | None = None       # picked off in_queue, work starts
    media_load_done: float | None = None    # image/audio/video decode finished
    prompt_done: float | None = None        # process_prompt (tokenize) finished
    shm_store_done: float | None = None     # tensors registered into SHM
    # Wall-clock spent inside ``Model.load_*`` calls, summed over every file.
    # A single checkpoint cannot separate this from the surrounding loop when
    # there are several files (pi0.5 sends 3 images), so it is accumulated.
    media_decode_time: float = 0.0
    inputs: list[InputInfo] = field(default_factory=list)


@dataclass
class PreprocessInput:
    request_id: str
    text: str | None

    # file_paths is modality: list of filenames
    file_paths: dict[str, list[str]] | None
    input_modalities: list[str]
    output_modalities: list[str]
    model_kwargs: dict
