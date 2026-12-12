"""Cache length that Hugging Face generation should treat as already consumed.

Prompt-tuning prefixes are stored in the remote KV cache and are not part of
``input_ids``. Reporting that longer length makes ``prepare_inputs_for_generation``
skip cropping, so the next step replays the user prompt on top of the prefix
and can exceed the cache reserved for ``pre_seq_len + prompt + new tokens``.
"""


def prompt_prefix_length(config) -> int:
    mode = getattr(config, "tuning_mode", None)
    if not mode or "ptune" not in mode:
        return 0
    length = getattr(config, "pre_seq_len", 0) or 0
    return int(length)


def generation_cache_length(token_count: int, prompt_length: int = 0) -> int:
    """Return how many ``input_ids`` are already represented in the remote cache.

    ``token_count`` is either the remote session position (which includes the
    prefix after the first prompt-tuning step) or this step's hidden length
    when that length still contains a prefix just prepended to the user tokens.
    A later decode step is shorter than the prefix, so passing the prefix
    length there leaves the new-token count unchanged.
    """
    token_count = int(token_count)
    prompt_length = int(prompt_length)
    if token_count < 0 or prompt_length < 0:
        raise ValueError("token_count and prompt_length must be non-negative")
    if prompt_length == 0 or token_count < prompt_length:
        return token_count
    return token_count - prompt_length
