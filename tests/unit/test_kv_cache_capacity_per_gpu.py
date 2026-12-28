"""KV cache capacity math across TP, PP and DP ranks (no external dependencies).

vLLM sizes the KV cache per GPU: each rank holds its share of the layers (PP)
and of the KV heads (TP, with heads replicated once tp > num_kv_heads), and the
MLA latent is kept whole on every TP rank. allocatable_kv_cache_memory returns
the sum over all tp * pp * dp GPUs, so these tests mock it with a fixed
per-GPU budget times the GPU count and check the results against that per-GPU
layout.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from planner import capacity_planner
from planner.capacity_planner import (
    KVCacheDetail,
    auto_max_model_len,
    max_concurrent_requests,
    per_gpu_kv_cache_bytes_per_token,
    replica_per_request_kv_cache_gb,
    total_kv_cache_blocks,
)

PER_GPU_KV_GIB = 40
GIB = 1024**3


def _gqa_config(num_layers: int, num_heads: int, num_kv_heads: int) -> Any:
    return SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        torch_dtype="bfloat16",
        num_hidden_layers=num_layers,
        hidden_size=num_heads * 128,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=128,
        max_position_embeddings=1_000_000,
    )


def _mla_config() -> Any:
    return SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"],
        model_type="deepseek_v3",
        torch_dtype="bfloat16",
        num_hidden_layers=61,
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        max_position_embeddings=1_000_000,
    )


@pytest.fixture
def per_gpu_budget(monkeypatch):
    """Give every GPU PER_GPU_KV_GIB of KV cache memory."""

    def fake_allocatable(
        model_name,
        model_config,
        gpu_memory,
        gpu_util=0.9,
        tp=1,
        pp=1,
        dp=1,
        max_model_len=None,
        batch_size=1,
        hf_token=None,
    ):
        return PER_GPU_KV_GIB * tp * pp * dp

    monkeypatch.setattr(capacity_planner, "allocatable_kv_cache_memory", fake_allocatable)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tp", "pp", "expected"),
    [
        # 64 layers x 2 x 128 head_dim x 8 KV heads x 2 bytes = 262144 bytes per token
        (1, 1, 262144),
        (2, 1, 131072),
        (8, 1, 32768),
        (1, 2, 131072),
        (2, 2, 65536),
        # 16 TP ranks share 8 KV heads: one head per rank, replicated
        (16, 1, 32768),
    ],
)
def test_per_gpu_bytes_per_token_gqa(tp, pp, expected):
    detail = KVCacheDetail("gqa", _gqa_config(64, 64, 8))
    assert per_gpu_kv_cache_bytes_per_token(detail, tp, pp) == expected


@pytest.mark.unit
def test_per_gpu_bytes_per_token_mqa_is_not_split_by_tp():
    detail = KVCacheDetail("mqa", _gqa_config(32, 32, 1))
    assert per_gpu_kv_cache_bytes_per_token(detail, 4, 1) == detail.per_token_memory_bytes


@pytest.mark.unit
@pytest.mark.parametrize(("tp", "pp"), [(1, 1), (8, 1), (8, 2)])
def test_per_gpu_bytes_per_token_mla_latent_is_whole_on_every_tp_rank(tp, pp):
    detail = KVCacheDetail("mla", _mla_config())
    # 61 layers x (512 + 64) x 2 bytes
    assert detail.per_token_memory_bytes == 70272
    assert per_gpu_kv_cache_bytes_per_token(detail, tp, pp) == 70272 / pp


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tp", "pp", "dp"),
    [(1, 1, 1), (2, 1, 1), (4, 1, 1), (1, 2, 1), (2, 2, 1), (2, 1, 2), (4, 2, 2)],
)
def test_total_kv_cache_blocks_matches_per_gpu_layout(per_gpu_budget, tp, pp, dp):
    config = _gqa_config(64, 64, 8)
    per_gpu_token_bytes = 262144 / (tp * pp)
    expected = int(PER_GPU_KV_GIB * GIB // (per_gpu_token_bytes * 16))

    blocks = total_kv_cache_blocks(
        "gqa", config, context_len=4096, gpu_memory=80, block_size=16, tp=tp, pp=pp, dp=dp
    )

    assert blocks == expected


@pytest.mark.unit
def test_total_kv_cache_blocks_mla_tp8(per_gpu_budget):
    blocks = total_kv_cache_blocks(
        "mla", _mla_config(), context_len=4096, gpu_memory=80, block_size=16, tp=8
    )
    assert blocks == int(PER_GPU_KV_GIB * GIB // (70272 * 16))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tp", "pp", "dp"),
    [(1, 1, 1), (2, 1, 1), (4, 1, 1), (1, 2, 1), (2, 1, 2), (1, 1, 4)],
)
def test_auto_max_model_len_fits_one_replica(per_gpu_budget, tp, pp, dp):
    config = _gqa_config(64, 64, 8)
    per_gpu_token_bytes = 262144 / (tp * pp)
    expected = int(PER_GPU_KV_GIB * GIB // per_gpu_token_bytes)

    assert auto_max_model_len("gqa", config, gpu_memory=80, tp=tp, pp=pp, dp=dp) == expected


@pytest.mark.unit
def test_auto_max_model_len_still_capped_at_max_position_embeddings(per_gpu_budget):
    config = _gqa_config(64, 64, 8)
    config.max_position_embeddings = 40960
    assert auto_max_model_len("gqa", config, gpu_memory=80, tp=4) == 40960


@pytest.mark.unit
def test_max_concurrent_requests_counts_replicated_kv_heads(per_gpu_budget):
    # 28 layers, 4 KV heads at TP=8: every rank keeps one whole head,
    # 28 x 2 x 128 x 1 x 2 = 14336 bytes per token on each GPU.
    config = _gqa_config(28, 28, 4)
    max_model_len = 32768
    per_gpu_request_gib = 14336 * max_model_len / GIB  # 0.4375 GiB

    actual = max_concurrent_requests("gqa", config, max_model_len, gpu_memory=80, tp=8)

    assert actual == int(PER_GPU_KV_GIB // per_gpu_request_gib)  # 91


@pytest.mark.unit
def test_max_concurrent_requests_mla_tp8(per_gpu_budget):
    max_model_len = 32768
    per_gpu_request_gib = 70272 * max_model_len / GIB

    actual = max_concurrent_requests("mla", _mla_config(), max_model_len, gpu_memory=80, tp=8)

    assert actual == int(PER_GPU_KV_GIB // per_gpu_request_gib)


@pytest.mark.unit
@pytest.mark.parametrize(("tp", "pp", "dp"), [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 1, 2)])
def test_max_concurrent_requests_unchanged_when_tp_divides_kv_heads(per_gpu_budget, tp, pp, dp):
    config = _gqa_config(64, 64, 8)
    max_model_len = 32768
    full_request_gib = 262144 * max_model_len / GIB

    actual = max_concurrent_requests(
        "gqa", config, max_model_len, gpu_memory=80, tp=tp, pp=pp, dp=dp
    )

    assert actual == int(PER_GPU_KV_GIB * tp * pp * dp // full_request_gib)


@pytest.mark.unit
@pytest.mark.parametrize(("tp", "pp"), [(1, 1), (2, 1), (8, 1), (2, 2)])
def test_replica_per_request_matches_unsharded_size_when_tp_divides_kv_heads(tp, pp):
    detail = KVCacheDetail("gqa", _gqa_config(64, 64, 8), context_len=32768)
    assert replica_per_request_kv_cache_gb(detail, tp, pp) == pytest.approx(
        detail.per_request_kv_cache_gb
    )


@pytest.mark.unit
def test_replica_per_request_counts_mla_latent_on_every_tp_rank():
    detail = KVCacheDetail("mla", _mla_config(), context_len=32768)
    assert replica_per_request_kv_cache_gb(detail, 8, 1) == pytest.approx(
        8 * detail.per_request_kv_cache_gb
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "tp", "pp", "dp"),
    [
        (_gqa_config(28, 28, 4), 8, 1, 1),
        (_gqa_config(64, 64, 8), 2, 2, 2),
        (_mla_config(), 8, 1, 1),
    ],
)
def test_max_concurrent_requests_divides_by_replica_per_request(per_gpu_budget, config, tp, pp, dp):
    max_model_len = 32768
    detail = KVCacheDetail("m", config, context_len=max_model_len)
    per_request_gib = replica_per_request_kv_cache_gb(detail, tp, pp)

    actual = max_concurrent_requests("m", config, max_model_len, gpu_memory=80, tp=tp, pp=pp, dp=dp)

    assert actual == int(PER_GPU_KV_GIB * tp * pp * dp // per_request_gib)
