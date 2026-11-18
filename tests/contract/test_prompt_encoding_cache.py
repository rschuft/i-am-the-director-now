"""S05.1 prompt-encoding cache: memoizes the pipeline's prompt_encoder block, without weights or CUDA.

Imports torch and the installed ltx-pipelines (CPU only). A fake encoder stands in for the
upstream ``PromptEncoder`` block and returns real ``EmbeddingsProcessorOutput`` tuples.
"""

import inspect
from importlib import metadata
from types import SimpleNamespace

import pytest

ltx_adapter = pytest.importorskip("i_am_the_director_now.inference.ltx_adapter")

import torch  # noqa: E402
from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessorOutput  # noqa: E402
from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
from ltx_pipelines.utils.blocks import PromptEncoder  # noqa: E402

from i_am_the_director_now.inference.protocol import DeviceInfo  # noqa: E402

BUNDLE = "ltx25-distilled@49b093a39c19"


class FakeEncoder:
    """Upstream ``PromptEncoder.__call__`` signature; output depends only on the prompt text."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.marker = "inner attribute"

    def __call__(self, prompts, *, enhance_first_prompt=False, enhance_prompt_image=None, enhance_prompt_seed=42,
                 enhance_static_cache=False):  # fmt: skip
        self.calls.append((list(prompts), dict(enhance_first_prompt=enhance_first_prompt,
                                               enhance_prompt_image=enhance_prompt_image)))  # fmt: skip
        out = []
        for p in prompts:
            seed = sum(p.encode("utf-8")) % 1000
            g = torch.Generator().manual_seed(seed)
            out.append(
                EmbeddingsProcessorOutput(
                    torch.randn(1, 8, 16, generator=g).to(torch.bfloat16),
                    torch.randn(1, 8, 4, generator=g).to(torch.bfloat16),
                    torch.ones(1, 8, dtype=torch.int64),
                )
            )
        return out


def _cache(capacity: int = 2) -> tuple[FakeEncoder, "ltx_adapter.PromptEncodingCache"]:
    inner = FakeEncoder()
    return inner, ltx_adapter.PromptEncodingCache(inner, bundle_id=BUNDLE, device="cpu", capacity=capacity)


def _same(a: EmbeddingsProcessorOutput, b: EmbeddingsProcessorOutput) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_identical_prompts_encode_once_and_return_equal_independent_tensors() -> None:
    inner, cache = _cache()
    (first,) = cache(["idle prompt"], enhance_first_prompt=False, enhance_static_cache=False,
                     enhance_prompt_image="C:\\m\\a.png")  # fmt: skip
    (second,) = cache(["idle prompt"], enhance_first_prompt=False, enhance_static_cache=False,
                      enhance_prompt_image="C:\\m\\other_anchor.png")  # fmt: skip
    assert len(inner.calls) == 1  # the anchor path is ignored when nothing is enhanced
    assert (cache.hits, cache.misses, cache.bypassed) == (1, 1, 0)
    assert isinstance(second, EmbeddingsProcessorOutput) and _same(first, second)
    assert second.video_encoding.dtype == torch.bfloat16
    # A hit hands out fresh copies: mutating them never corrupts the cached entry.
    second.video_encoding.zero_()
    (third,) = cache(["idle prompt"])
    assert _same(first, third) and third.video_encoding.data_ptr() != second.video_encoding.data_ptr()
    assert len(inner.calls) == 1


def test_key_is_bundle_and_exact_prompt_text() -> None:
    inner, cache = _cache()
    cache(["set the table"])
    cache(["set the table "])  # one trailing space is a different prompt
    cache(["Set the table"])
    assert len(inner.calls) == 3 and cache.misses == 3
    other = ltx_adapter.PromptEncodingCache(inner, bundle_id="ltx25-distilled@000000000000", device="cpu")
    assert other.key(["a"]) != cache.key(["a"]) and cache.key(["a"]) == (BUNDLE, ("a",))


def test_lru_eviction_keeps_the_most_recently_used_entries() -> None:
    inner, cache = _cache(capacity=2)
    cache(["a"])
    cache(["b"])
    cache(["a"])  # hit; a becomes most recent
    cache(["c"])  # evicts b
    assert len(cache) == 2
    cache(["a"])
    assert [c[0] for c in inner.calls] == [["a"], ["b"], ["c"]]
    cache(["b"])  # was evicted: encoded again
    assert [c[0] for c in inner.calls][-1] == ["b"] and len(cache) == 2
    cache.clear()
    assert len(cache) == 0
    cache(["a"])
    assert [c[0] for c in inner.calls][-1] == ["a"]


def test_enhanced_prompts_are_never_cached() -> None:
    inner, cache = _cache()
    for _ in range(2):
        cache(["p"], enhance_first_prompt=True, enhance_prompt_image="C:\\m\\a.png", enhance_static_cache=False)
    assert len(inner.calls) == 2 and cache.bypassed == 2 and len(cache) == 0
    assert inner.calls[0][1] == {"enhance_first_prompt": True, "enhance_prompt_image": "C:\\m\\a.png"}


def test_cache_guard_accepts_the_pinned_upstream_and_trips_on_change() -> None:
    source = inspect.getsource(PromptEncoder.__call__)
    ltx_adapter.check_upstream_prompt_encoder(source, metadata.version("ltx-pipelines"))
    with pytest.raises(RuntimeError, match="Re-review its key"):
        ltx_adapter.check_upstream_prompt_encoder(source + "#", metadata.version("ltx-pipelines"))
    # The pipeline consumes only the block's return value; the call it makes is what the cache serves.
    prepare = inspect.getsource(DistilledPipeline._prepare_run)
    assert "(ctx_p,) = self.prompt_encoder(" in prepare and "enhance_first_prompt=enhance_prompt" in prepare
    assert "prompt_embeddings" not in inspect.signature(DistilledPipeline.__call__).parameters


def test_adapter_wraps_the_pipeline_prompt_encoder_with_the_cache() -> None:
    inner = FakeEncoder()
    block = lambda *a, **k: None  # noqa: E731
    pipeline = SimpleNamespace(prompt_encoder=inner, image_conditioner=block, stage=block, upsampler=block,
                               video_decoder=block, audio_decoder=block)  # fmt: skip
    adapter = ltx_adapter.LtxAdapter(pipeline, torch.device("cpu"), DeviceInfo("cpu", "0.0", 1), BUNDLE)
    assert adapter.prompt_cache.key(["x"])[0] == BUNDLE
    a = pipeline.prompt_encoder(["idle"], enhance_first_prompt=False)
    b = pipeline.prompt_encoder(["idle"], enhance_first_prompt=False)
    assert len(inner.calls) == 1 and _same(a[0], b[0])
    assert pipeline.prompt_encoder.marker == "inner attribute"  # attribute access still reaches the block
    adapter.close()
    assert len(adapter.prompt_cache) == 0


def test_startup_warm_up_makes_the_first_pipeline_call_with_that_prompt_a_hit() -> None:
    from i_am_the_director_now.inference import recipe

    inner = FakeEncoder()
    block = lambda *a, **k: None  # noqa: E731
    pipeline = SimpleNamespace(prompt_encoder=inner, image_conditioner=block, stage=block, upsampler=block,
                               video_decoder=block, audio_decoder=block)  # fmt: skip
    adapter = ltx_adapter.LtxAdapter(pipeline, torch.device("cpu"), DeviceInfo("cpu", "0.0", 1), BUNDLE)
    adapter.warm_prompt_cache([recipe.IDLE_PROMPT])
    assert len(inner.calls) == 1 and inner.calls[0][0] == [recipe.IDLE_PROMPT]
    # Exactly the call DistilledPipeline makes for a non-enhanced idle render (distilled.py:284-289).
    pipeline.prompt_encoder([recipe.IDLE_PROMPT], enhance_first_prompt=False, enhance_static_cache=False,
                            enhance_prompt_image=None)  # fmt: skip
    assert len(inner.calls) == 1 and adapter.prompt_cache.hits == 1 and adapter.prompt_cache.misses == 1
