"""Prompt-tuning must not report prefix tokens as cached input_ids.

Concrete failure this locks:

* tuning_mode is ptune or deep_ptune, pre_seq_len=8, user prompt length=5,
  max_new_tokens=2. The server reserves 8+5+2=15 positions.
* The first step stores the 8 prefix tokens plus the 5 user tokens, so the
  remote session position is 13.
* Llama, Qwen3, and Gemma 4 generation overrides crop only when the reported
  cache length is shorter than input_ids. Reporting 13 against the next
  6-token input skips the crop and replays all 6 tokens.
* 13+6 exceeds the reserved 15 and raises Maximum length exceeded. Reporting
  the 5 user tokens instead sends the single new token (13+1 <= 15).
"""

from types import SimpleNamespace

import torch

from bloombee.client.prompt_cache import generation_cache_length, prompt_prefix_length


def _crop_like_prepare_inputs(past_length: int, input_len: int) -> int:
    """Same comparison as Llama/Qwen3/Gemma4 prepare_inputs_for_generation."""
    past_length = torch.tensor([past_length])
    input_ids = torch.arange(input_len).view(1, -1)
    attention_mask = torch.ones_like(input_ids)
    if attention_mask.shape[1] > input_ids.shape[1]:
        input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
    elif past_length < input_ids.shape[1]:
        input_ids = input_ids[:, past_length:]
    return int(input_ids.shape[1])


def test_prompt_prefix_is_omitted_from_the_length_generation_sees():
    config = SimpleNamespace(tuning_mode="ptune", pre_seq_len=8)
    assert prompt_prefix_length(config) == 8
    assert prompt_prefix_length(SimpleNamespace(tuning_mode="deep_ptune", pre_seq_len=8)) == 8
    assert prompt_prefix_length(SimpleNamespace(tuning_mode=None, pre_seq_len=8)) == 0

    remote_after_prefill = 5 + 8
    reported = generation_cache_length(remote_after_prefill, prompt_prefix_length(config))
    assert reported == 5
    assert _crop_like_prepare_inputs(reported, input_len=6) == 1
    assert _crop_like_prepare_inputs(remote_after_prefill, input_len=6) == 6

    # Reserved length is pre_seq_len + user prompt + max_new_tokens.
    assert remote_after_prefill + 6 > 8 + 5 + 2
    assert remote_after_prefill + 1 <= 8 + 5 + 2


def test_resumed_session_reports_user_tokens_only():
    # A later generate() injects the remote session position, which still
    # includes the prefix. The input is the user tokens so far plus one new token.
    remote = 5 + 8 + 2
    reported = generation_cache_length(remote, 8)
    assert reported == 7
    assert _crop_like_prepare_inputs(reported, input_len=8) == 1
    assert _crop_like_prepare_inputs(remote, input_len=8) == 8


def test_later_decode_and_ordinary_steps_keep_their_token_counts():
    assert generation_cache_length(5 + 8 + 3, 8) == 8
    # A one-token decode step is shorter than the prefix, so it is not stripped.
    assert generation_cache_length(1, 8) == 1
    assert generation_cache_length(5, 0) == 5
    assert generation_cache_length(0, 8) == 0
