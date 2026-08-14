"""Pin the Pi0.5 prefix embedding scales to openpi's convention.

These two constants are the single easiest thing to get wrong in the whole
prefix path, and the hardest to notice: a per-token scalar is erased from every
layer's *inputs* by RMSNorm, so an inflated prefix still reproduces a correct
reference's layer-0 K/V bit-for-bit, and only diverges from layer 1 onward
through the un-normalized residual stream. mstar shipped with images at
``sqrt(H)`` and text at ``H`` -- both 45.25x too large at H=2048 -- and every
existing test missed it, because the tests that cover the prefix borrow
lerobot's embeddings (so they are blind to our scales) and the only
openpi-faithful test stops below the prefix.

So this asserts the values directly, against the openpi source lines cited for
each. Deliberately weight-free and GPU-free: it builds a tiny model on the meta
device, runs in milliseconds, and needs no checkpoint. Numerical end-to-end
agreement against real lerobot weights is covered by
test/pi05/probe_mstar_vs_lerobot.py.
"""

import dataclasses
import math

import pytest
import torch

from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05TimeMLP
from mstar.model.pi05.components.paligemma import Pi05PaliGemmaExpert
from mstar.model.pi05.config import Pi05Config
from mstar.model.pi05.submodules import Pi05LLMSubmodule

# Deliberately not 2048: at hidden_size=2048 the buggy text scale (H) and a
# hypothetical H**0.5 differ by exactly the same 45.25 factor as the image
# branch, so a test written at the production width cannot tell "images got the
# text scale" apart from other mixups. A non-power-of-two width also makes
# sqrt(H) irrational, so an accidental integer scale cannot pass by rounding.
TINY_HIDDEN = 72


def _tiny_config() -> Pi05Config:
    return Pi05Config(
        hidden_size=TINY_HIDDEN,
        action_hidden_size=32,
        num_layers=2,
        num_qo_heads=2,
        num_kv_heads=1,
        head_dim=8,
        pali_intermediate_size=48,
        action_intermediate_size=24,
        vocab_size=64,
    )


def _build_submodule(config: Pi05Config) -> Pi05LLMSubmodule:
    """Build a Pi05LLMSubmodule with no real weights.

    Experts live on the meta device (shapes only, no allocation); embed_tokens
    is a real small tensor so the text scale can be checked numerically.
    """
    with torch.device("meta"):
        paligemma = Pi05PaliGemmaExpert(config)
        action_expert = Pi05ActionExpert(config)
        time_mlp = Pi05TimeMLP(config.action_hidden_size)
        action_in_proj = torch.nn.Linear(config.action_dim, config.action_hidden_size)
        action_out_proj = torch.nn.Linear(config.action_hidden_size, config.action_dim)

    embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    return Pi05LLMSubmodule(
        embed_tokens=embed_tokens,
        paligemma=paligemma,
        action_expert=action_expert,
        action_in_proj=action_in_proj,
        action_out_proj=action_out_proj,
        time_mlp=time_mlp,
        config=config,
    )


@pytest.fixture(scope="module")
def submodule() -> Pi05LLMSubmodule:
    return _build_submodule(_tiny_config())


def test_image_embed_scale_is_one(submodule):
    """openpi appends projector output UNSCALED.

    jax: openpi/src/openpi/models/pi0.py:114-116 concatenates
    ``PaliGemma.img(...)`` with no multiply.
    pytorch: openpi/src/openpi/models_pytorch/gemma_pytorch.py:84-85 returns
    ``get_image_features(...)`` directly, and openpi deletes transformers'
    internal ``/ sqrt(hidden)`` in
    openpi/src/openpi/transformers_replace/models/paligemma/modeling_paligemma.py:242-245.
    """
    assert submodule._image_embed_scale == 1.0, (
        f"image_embed_scale must be 1.0 (openpi feeds projector output unscaled), "
        f"got {submodule._image_embed_scale}. A value of sqrt(hidden)="
        f"{math.sqrt(TINY_HIDDEN):.4f} is the historical bug."
    )


def test_text_embed_scale_is_sqrt_hidden(submodule):
    """openpi applies sqrt(hidden_size) to text exactly once.

    jax: ``Embedder.encode`` does ``x *= sqrt(embed_dim)``
    (openpi/src/openpi/models/gemma.py:150).
    pytorch: ``lang_emb * sqrt(lang_emb_dim)`` over a plain nn.Embedding
    (openpi/src/openpi/models_pytorch/pi0_pytorch.py:215-217).
    """
    expected = math.sqrt(TINY_HIDDEN)
    assert submodule._text_embed_scale == pytest.approx(expected), (
        f"text_embed_scale must be sqrt(hidden)={expected:.4f} (openpi scales text "
        f"exactly once), got {submodule._text_embed_scale}. A value of "
        f"hidden={TINY_HIDDEN} is the historical bug -- it double-applies the "
        "factor, on the false premise that embed_tokens carries an internal "
        "embed_scale."
    )


def test_embed_tokens_scaled_applies_exactly_one_sqrt_hidden(submodule):
    """The scale must reach the actual embedding path, not just the attribute."""
    ids = torch.tensor([1, 5, 17], dtype=torch.long)
    raw = submodule.embed_tokens(ids)
    scaled = submodule._embed_tokens_scaled(ids)
    torch.testing.assert_close(scaled, raw * math.sqrt(TINY_HIDDEN))


def test_scales_track_hidden_size(submodule):
    """text scale is derived from hidden_size, not hardcoded for H=2048."""
    other = _build_submodule(dataclasses.replace(_tiny_config(), hidden_size=128))
    assert other._text_embed_scale == pytest.approx(math.sqrt(128))
    assert other._image_embed_scale == 1.0


def test_image_and_text_scales_differ():
    """Guard against 'fixing' this by making both branches equal.

    The two branches are genuinely asymmetric in openpi. An earlier partial
    diagnosis proposed changing only the text scale, which preserves the
    image/text ratio bug; setting both to the same value is the mirror error.
    """
    sub = _build_submodule(_tiny_config())
    assert sub._image_embed_scale != sub._text_embed_scale
