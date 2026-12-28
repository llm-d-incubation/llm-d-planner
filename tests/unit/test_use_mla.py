"""MLA detection follows vLLM: the text config's model_type plus a kv_lora_rank.

The configs below copy the attention fields of the public HuggingFace configs
of each model, so no network access is needed.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from planner.capacity_planner import AttentionType, KVCacheDetail, use_mla


def _deepseek_style(
    architecture: str,
    model_type: str,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    kv_lora_rank: int | None = 512,
    head_dim: int | None = None,
) -> Any:
    return SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        torch_dtype="bfloat16",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=64,
    )


def _kimi_k25() -> Any:
    """Kimi-K2.5 nests a kimi_k2 (DeepSeek V3 layout) text config in a VLM config."""
    text_config = _deepseek_style("DeepseekV3ForCausalLM", "kimi_k2", 61, 7168, 64)
    return SimpleNamespace(
        architectures=["KimiK25ForConditionalGeneration"],
        model_type="kimi_k25",
        torch_dtype="bfloat16",
        text_config=text_config,
    )


MLA_MODELS = {
    "deepseek-ai/DeepSeek-V3": (
        _deepseek_style("DeepseekV3ForCausalLM", "deepseek_v3", 61, 7168, 128),
        61,
    ),
    "deepseek-ai/DeepSeek-V3.2": (
        _deepseek_style("DeepseekV32ForCausalLM", "deepseek_v32", 61, 7168, 128),
        61,
    ),
    "zai-org/GLM-5": (
        _deepseek_style("GlmMoeDsaForCausalLM", "glm_moe_dsa", 78, 6144, 64, head_dim=64),
        78,
    ),
    "zai-org/GLM-4.7-Flash": (
        _deepseek_style("Glm4MoeLiteForCausalLM", "glm4_moe_lite", 47, 2048, 20),
        47,
    ),
    "moonshotai/Kimi-K2.5": (_kimi_k25(), 61),
}


@pytest.mark.unit
@pytest.mark.parametrize("model_name", list(MLA_MODELS))
def test_mla_models_use_latent_kv_size(model_name):
    config, num_layers = MLA_MODELS[model_name]
    detail = KVCacheDetail(model_name, config)

    assert detail.attention_type == AttentionType.MLA
    # layers x (kv_lora_rank + qk_rope_head_dim) x 2 bytes (bf16)
    assert detail.per_token_memory_bytes == num_layers * (512 + 64) * 2


@pytest.mark.unit
def test_deepseek_v2_without_kv_lora_rank_is_not_mla():
    """deepseek-vl2-tiny ships a deepseek_v2 text config without kv_lora_rank."""
    config = _deepseek_style(
        "DeepseekV2ForCausalLM", "deepseek_v2", 12, 1280, 10, kv_lora_rank=None
    )

    assert not use_mla(config)
    detail = KVCacheDetail("deepseek-ai/deepseek-vl2-tiny", config)
    assert detail.attention_type == AttentionType.MHA


@pytest.mark.unit
def test_gqa_model_is_not_mla():
    config = SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        num_hidden_layers=64,
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
    )

    assert not use_mla(config)
