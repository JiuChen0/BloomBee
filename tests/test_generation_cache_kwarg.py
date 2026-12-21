"""Transformers 5.24+ generate() passes the remote cache as ``cache``."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import bloombee.models.bloom.model as bloom_model
import bloombee.models.deepseekv3.model as deepseek_model
import bloombee.models.falcon.model as falcon_model
import bloombee.models.gemma4.model as gemma4_model
import bloombee.models.glm4_moe_lite.model as glm_model
import bloombee.models.gpt_oss.model as gpt_oss_model
import bloombee.models.llama.model as llama_model
import bloombee.models.mixtral.model as mixtral_model
import bloombee.models.nemotron_h.model as nemotron_model
import bloombee.models.qwen3.model as qwen3_model
import bloombee.models.smollm3.model as smollm3_model
from bloombee.client.remote_generation import RemotePastKeyValues
from bloombee.models.bloom.config import DistributedBloomConfig
from bloombee.models.bloom.model import DistributedBloomForCausalLM
from bloombee.models.deepseekv3.config import DistributedDeepseekV3Config
from bloombee.models.deepseekv3.model import DistributedDeepseekV3ForCausalLM
from bloombee.models.falcon.config import DistributedFalconConfig
from bloombee.models.falcon.model import DistributedFalconForCausalLM
from bloombee.models.gemma4.config import DistributedGemma4Config
from bloombee.models.gemma4.model import DistributedGemma4ForCausalLM
from bloombee.models.glm4_moe_lite.config import DistributedGlm4MoeLiteConfig
from bloombee.models.glm4_moe_lite.model import DistributedGlm4MoeLiteForCausalLM
from bloombee.models.gpt_oss.config import DistributedGptOssConfig
from bloombee.models.gpt_oss.model import DistributedGptOssForCausalLM
from bloombee.models.llama.config import DistributedLlamaConfig
from bloombee.models.llama.model import DistributedLlamaForCausalLM, DistributedLlamaModel
from bloombee.models.mixtral.config import DistributedMixtralConfig
from bloombee.models.mixtral.model import DistributedMixtralForCausalLM
from bloombee.models.nemotron_h.config import DistributedNemotronHConfig
from bloombee.models.nemotron_h.model import DistributedNemotronHForCausalLM
from bloombee.models.qwen3.config import DistributedQwen3Config
from bloombee.models.qwen3.model import DistributedQwen3ForCausalLM
from bloombee.models.smollm3.config import DistributedSmolLM3Config
from bloombee.models.smollm3.model import DistributedSmolLM3ForCausalLM
from bloombee.utils.cache_compat import generation_cache_model_inputs, generation_uses_cache_kwarg, resolve_remote_cache


class _LocalRemoteLayers(torch.nn.Module):
    def __init__(self, config, dht=None):
        super().__init__()
        self.active_session = None

    @property
    def position(self):
        return self.active_session.position if self.active_session is not None else 0

    @contextmanager
    def use_session(self, session):
        previous = self.active_session
        self.active_session = session
        try:
            yield session
        finally:
            self.active_session = previous

    def forward(self, hidden_states, **kwargs):
        self.active_session.position += hidden_states.shape[1]
        return hidden_states


def test_resolve_remote_cache_accepts_either_name():
    cache = RemotePastKeyValues()
    assert resolve_remote_cache(cache=cache) is cache
    assert resolve_remote_cache(past_key_values=cache) is cache
    assert resolve_remote_cache(kwargs={"cache": cache}) is cache
    with pytest.raises(ValueError, match="cannot specify both"):
        resolve_remote_cache(past_key_values=cache, cache=RemotePastKeyValues())


def test_generation_cache_model_inputs_matches_installed_transformers():
    cache = RemotePastKeyValues()
    payload = generation_cache_model_inputs(cache)
    if generation_uses_cache_kwarg():
        assert payload == {"cache": cache}
    else:
        assert payload == {"past_key_values": cache}


def test_llama_forward_accepts_transformers_cache_kwarg(monkeypatch):
    monkeypatch.setattr(llama_model, "RemoteSequential", _LocalRemoteLayers)
    config = DistributedLlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
    )
    model = DistributedLlamaModel(config).eval()
    session = SimpleNamespace(position=0, output_ids=None)
    cache = RemotePastKeyValues()
    with model.layers.use_session(session):
        outputs = model(torch.tensor([[1, 2, 3]]), cache=cache, use_cache=True)
    returned_cache = getattr(outputs, "cache", None)
    if returned_cache is None:
        returned_cache = getattr(outputs, "past_key_values", None)
    assert returned_cache is cache
    assert session.position == 3


def _patch_local_causal_lm(monkeypatch, module):
    monkeypatch.setattr(module, "RemoteSequential", _LocalRemoteLayers)
    monkeypatch.setattr(
        module, "LMHead", lambda config: torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    )


def _causal_lm_for_family(family):
    common = dict(bos_token_id=1, eos_token_id=None, pad_token_id=0)
    if family == "llama":
        return DistributedLlamaForCausalLM(
            DistributedLlamaConfig(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                vocab_size=32,
                **common,
            )
        )
    if family == "falcon":
        return DistributedFalconForCausalLM(
            DistributedFalconConfig(
                hidden_size=16,
                num_attention_heads=4,
                num_hidden_layers=1,
                vocab_size=64,
                tie_word_embeddings=False,
                **common,
            )
        )
    if family == "bloom":
        return DistributedBloomForCausalLM(
            DistributedBloomConfig(hidden_size=16, n_head=4, n_layer=1, vocab_size=32, **common)
        )
    if family == "qwen3":
        return DistributedQwen3ForCausalLM(
            DistributedQwen3Config(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                vocab_size=32,
                **common,
            )
        )
    if family == "smollm3":
        return DistributedSmolLM3ForCausalLM(
            DistributedSmolLM3Config(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                vocab_size=32,
                **common,
            )
        )
    if family == "gemma4":
        return DistributedGemma4ForCausalLM(
            DistributedGemma4Config(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                vocab_size=32,
                **common,
            )
        )
    if family == "mixtral":
        return DistributedMixtralForCausalLM(
            DistributedMixtralConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_local_experts=2,
                num_experts_per_tok=1,
                tie_word_embeddings=False,
                **common,
            )
        )
    if family == "deepseek":
        return DistributedDeepseekV3ForCausalLM(
            DistributedDeepseekV3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                moe_intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                n_routed_experts=2,
                num_experts_per_tok=1,
                n_shared_experts=1,
                **common,
            )
        )
    if family == "nemotron":
        return DistributedNemotronHForCausalLM(
            DistributedNemotronHConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                hybrid_override_pattern="*-",
                **common,
            )
        )
    if family == "glm":
        return DistributedGlm4MoeLiteForCausalLM(
            DistributedGlm4MoeLiteConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                n_routed_experts=2,
                num_experts_per_tok=1,
                **common,
            )
        )
    if family == "gpt_oss":
        return DistributedGptOssForCausalLM(
            DistributedGptOssConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_local_experts=2,
                num_experts_per_tok=1,
                **common,
            )
        )
    raise AssertionError(family)


_FAMILY_MODULES = {
    "llama": llama_model,
    "falcon": falcon_model,
    "bloom": bloom_model,
    "qwen3": qwen3_model,
    "smollm3": smollm3_model,
    "gemma4": gemma4_model,
    "mixtral": mixtral_model,
    "deepseek": deepseek_model,
    "nemotron": nemotron_model,
    "glm": glm_model,
    "gpt_oss": gpt_oss_model,
}


@pytest.mark.parametrize("family", list(_FAMILY_MODULES))
def test_generate_keeps_remote_cache_across_decode_steps(monkeypatch, family):
    _patch_local_causal_lm(monkeypatch, _FAMILY_MODULES[family])
    if family == "gpt_oss":
        # GPT-OSS reuses the Qwen3 client stack, including RemoteSequential.
        _patch_local_causal_lm(monkeypatch, qwen3_model)
    model = _causal_lm_for_family(family).eval()

    monkeypatch.setattr(model, "_fast_generate_eligible", lambda *args, **kwargs: False)
    session = SimpleNamespace(position=0, output_ids=None)
    forwarded = []
    hook = model.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: forwarded.append(kwargs.get("input_ids", args[0] if args else None).clone()),
        with_kwargs=True,
    )
    try:
        prompt = torch.tensor([[1, 2, 3, 4]])
        output = model.generate(prompt, max_new_tokens=3, do_sample=False, session=session)
    finally:
        hook.remove()

    assert output.shape[1] == prompt.shape[1] + 3
    # Prefill sees the prompt; each later step must see only the newest token.
    assert forwarded[0].shape[1] == prompt.shape[1]
    assert all(step.shape[1] == 1 for step in forwarded[1:])
    assert session.position == output.shape[1] - 1
