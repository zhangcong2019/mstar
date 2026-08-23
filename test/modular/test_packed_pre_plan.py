"""Tests for pre-planning FlashInfer *packed* (prefill-style) captures.

Pre-plan used to be BASIC_BATCHED-only: ``pre_plan_for_batch`` resolved its
graph key through ``_get_basic_batched_key_for``, which returns None for
anything else, so a packed prefill capture always planned inline on the GPU
thread. Packed captures now participate when the caller supplies
``num_tokens``/``seq_lens`` (pi05 prefill gets them from
``Pi05LLMSubmodule.predict_input_seq_lens``, which reads tensor shapes only
and so can run before the vit output's values exist).

Because those seq_lens are *predicted*, the pre-plan records a
``PrePlanSignature`` and ``plan_attention`` re-plans inline on mismatch rather
than replaying against the wrong plan. Covered here:

  - packed key resolution routes through ``_get_key_for`` (token buckets);
  - the padding tail is planned as ZERO-length slots, matching what the
    replay path's ``_zero_padding_input`` makes the submodule ask for;
  - a BASIC_BATCHED capture with input_seq_len != 1 and undeclared causality
    is refused rather than guessed;
  - signature accept skips the inline plan; signature mismatch falls through.
"""

from __future__ import annotations

import sys
import types

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.cache_manager import PrePlanSignature
from mstar.engine.cuda_graph_runner import (
    CudaGraphData,
    CudaGraphKey,
    CudaGraphRunner,
    CudaGraphSlot,
)


class _StubCM:
    """Records plan_attention calls instead of touching FlashInfer."""

    def __init__(self, request_ids: list[str]):
        self.request_ids = list(request_ids)
        self.active_labels: dict[str, str] = {}
        self._pre_planned_labels: set[str] = set()
        self._pre_plan_signatures: dict[str, PrePlanSignature] = {}
        self._plan_done_event = None
        self.calls: list[dict] = []

    def plan_attention(self, seq_lens, dtype, is_causal, label, **kwargs):
        self.calls.append(
            {
                "seq_lens": list(seq_lens),
                "dtype": dtype,
                "is_causal": is_causal,
                "label": label,
                # Snapshot: pre_plan aliases real rids on only for the call.
                "request_ids": list(self.request_ids),
            }
        )


def _packed_config(labels=("main",), causal=False):
    return types.SimpleNamespace(labels=list(labels), causal_attention=causal)


def _basic_config(input_seq_len: int, labels=("main",)):
    """BASIC_BATCHED-shaped config: no ``causal_attention`` attribute."""
    return types.SimpleNamespace(
        labels=list(labels),
        single_request_inputs=types.SimpleNamespace(input_seq_len=input_seq_len),
    )


def _make_runner(key: CudaGraphKey, config, padded_rids: list[str]) -> CudaGraphRunner:
    runner = CudaGraphRunner.__new__(CudaGraphRunner)
    runner.enable_nvtx = False
    runner.autocast_dtype = torch.bfloat16
    cm = _StubCM(padded_rids)
    runner.graphs = {
        key: CudaGraphData(
            config=config,
            bs=key.bs,
            index=0,
            slots=[
                CudaGraphSlot(
                    graph=object(),
                    static_inputs={},
                    static_outputs={},
                    static_cache_manager=cm,
                )
            ],
        )
    }
    # Exact-match stand-ins for the padding/bucket resolution, which would
    # otherwise need real capture configs.
    runner._get_key_for = lambda batch_size, num_tokens, graph_walk, requires_cfg: (
        key
        if (
            graph_walk == key.graph_walk
            and requires_cfg == key.requires_cfg
            and batch_size <= key.bs
            and num_tokens <= key.num_tokens
        )
        else None
    )
    runner._get_basic_batched_key_for = lambda graph_walk, requires_cfg, batch_size: (
        key
        if (
            graph_walk == key.graph_walk
            and requires_cfg == key.requires_cfg
            and batch_size <= key.bs
        )
        else None
    )
    # No plan_stream in a CPU-only test: pre_plan takes the inline branch.
    runner._get_or_make_plan_stream = lambda: None
    return runner, cm


class TestPackedPrePlan:
    def test_packed_plans_with_zero_padded_tail(self):
        """A 1-of-2 packed batch plans [910, 0], not [910] or [910, 910].

        The replay path pads to padded_bs with ``_zero_padding_input``
        (input_seq_len=0), so the submodule's preprocess passes exactly this
        list to plan_attention. Planning the tail as a copy of the real
        length would over-allocate qo_indptr and mis-plan attention.
        """
        key = CudaGraphKey("prefill", False, 2, 1024)
        runner, cm = _make_runner(key, _packed_config(), ["d0", "d1"])

        applied = runner.pre_plan_for_batch(
            graph_walk="prefill",
            requires_cfg=False,
            request_ids=["r0"],
            per_request_info={},
            num_tokens=910,
            seq_lens=[910],
        )

        assert applied is True
        assert len(cm.calls) == 1
        assert cm.calls[0]["seq_lens"] == [910, 0]
        assert cm.calls[0]["is_causal"] is False
        assert cm.calls[0]["dtype"] is torch.bfloat16
        # Real rid aliased into slot 0, dummy tail preserved.
        assert cm.calls[0]["request_ids"] == ["r0", "d1"]
        # Aliasing is undone after the call.
        assert cm.request_ids == ["d0", "d1"]

    def test_records_signature_for_every_label(self):
        key = CudaGraphKey("prefill", False, 2, 1024)
        runner, cm = _make_runner(
            key, _packed_config(labels=("main", "cfg_img")), ["d0", "d1"]
        )

        runner.pre_plan_for_batch(
            graph_walk="prefill", requires_cfg=False, request_ids=["r0"],
            per_request_info={}, num_tokens=910, seq_lens=[910],
        )

        assert cm._pre_planned_labels == {"main", "cfg_img"}
        assert set(cm._pre_plan_signatures) == {"main", "cfg_img"}
        sig = cm._pre_plan_signatures["main"]
        assert sig.seq_lens == (910, 0)
        assert sig.is_causal is False

    def test_refuses_when_seq_lens_exceed_padded_batch(self):
        """More real requests than the capture's padded batch size can't be
        planned into this slot — refuse rather than truncate."""
        key = CudaGraphKey("prefill", False, 2, 1024)
        runner, cm = _make_runner(key, _packed_config(), ["d0", "d1"])

        assert runner.pre_plan_for_batch(
            graph_walk="prefill", requires_cfg=False,
            request_ids=["r0", "r1", "r2"], per_request_info={},
            num_tokens=300, seq_lens=[100, 100, 100],
        ) is False
        assert cm.calls == []

    def test_no_matching_packed_key_is_refused(self):
        key = CudaGraphKey("prefill", False, 2, 1024)
        runner, cm = _make_runner(key, _packed_config(), ["d0", "d1"])

        assert runner.pre_plan_for_batch(
            graph_walk="prefill", requires_cfg=False, request_ids=["r0"],
            per_request_info={}, num_tokens=99999, seq_lens=[99999],
        ) is False
        assert cm.calls == []

    def test_basic_batched_multi_token_causality_refused(self):
        """pi05's action_gen: BASIC_BATCHED, input_seq_len=action_horizon,
        needs is_causal=False — but the config doesn't declare causality, and
        a multi-token plan routes to the PREFILL wrapper where the guess is
        load-bearing. Refuse instead of silently planning causal attention.
        """
        key = CudaGraphKey("action_gen", False, 2, 30)
        runner, cm = _make_runner(key, _basic_config(input_seq_len=15), ["d0", "d1"])

        assert runner.pre_plan_for_batch(
            graph_walk="action_gen", requires_cfg=False,
            request_ids=["r0"], per_request_info={},
        ) is False
        assert cm.calls == []

    def test_basic_batched_decode_still_pre_plans(self):
        """input_seq_len == 1 lands on the DECODE wrapper, whose plan() takes
        no causal argument at all — safe, and the pre-existing behaviour."""
        key = CudaGraphKey("decode", False, 2, 2)
        runner, cm = _make_runner(key, _basic_config(input_seq_len=1), ["d0", "d1"])

        assert runner.pre_plan_for_batch(
            graph_walk="decode", requires_cfg=False,
            request_ids=["r0"], per_request_info={},
        ) is True
        assert cm.calls[0]["seq_lens"] == [1, 1]
        assert cm._pre_plan_signatures["main"].seq_lens == (1, 1)


class TestPrePlanSignature:
    def test_matches_exact(self):
        sig = PrePlanSignature((910, 0), False, torch.bfloat16)
        assert sig.matches([910, 0], False, torch.bfloat16)

    @pytest.mark.parametrize(
        "seq_lens, is_causal, dtype",
        [
            ([911, 0], False, torch.bfloat16),   # mispredicted token count
            ([910], False, torch.bfloat16),      # unpadded
            ([910, 0], True, torch.bfloat16),    # wrong causality
            ([910, 0], False, torch.float16),    # wrong dtype
        ],
    )
    def test_rejects_mismatch(self, seq_lens, is_causal, dtype):
        sig = PrePlanSignature((910, 0), False, torch.bfloat16)
        assert not sig.matches(seq_lens, is_causal, dtype)


class TestPredictInputSeqLens:
    def test_base_submodule_declines(self):
        """The base hook returns None so submodules that haven't opted in keep
        planning inline."""
        from mstar.model.submodule_base import NodeSubmodule

        batch = types.SimpleNamespace(graph_walk="prefill", request_ids=["r0"])
        assert NodeSubmodule.predict_input_seq_lens(object(), batch) is None

    def _pi05_hook(self):
        from mstar.model.pi05.submodules import Pi05LLMSubmodule

        return Pi05LLMSubmodule.predict_input_seq_lens

    def _batch(self, walk, per_rid):
        return types.SimpleNamespace(
            graph_walk=walk,
            request_ids=list(per_rid),
            per_request_input_tensors=per_rid,
        )

    def test_pi05_prefill_sums_img_and_text_lengths(self):
        """Prefix length is img_emb.shape[0] + text_ids.shape[0] — shapes only,
        so it's knowable while the vit graph is still producing the values."""
        batch = self._batch("prefill", {
            "r0": {
                "img_emb": [torch.zeros(768, 2048)],
                "text_inputs": [torch.zeros(142, dtype=torch.long)],
            },
        })
        assert self._pi05_hook()(object(), batch) == [910]

    def test_pi05_declines_other_walks(self):
        batch = self._batch("action_gen", {"r0": {}})
        assert self._pi05_hook()(object(), batch) is None

    def test_pi05_declines_on_missing_inputs(self):
        """A speculated batch whose placeholder inputs aren't populated yet
        must decline, not guess — the consumer would plan the wrong length."""
        batch = self._batch("prefill", {
            "r0": {"img_emb": [torch.zeros(768, 2048)]},  # no text_inputs
        })
        assert self._pi05_hook()(object(), batch) is None
