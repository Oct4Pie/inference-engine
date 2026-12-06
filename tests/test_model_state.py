"""Exercise the real native decoder with a small, local Qwen checkpoint."""

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from _engine import Input, Model
from bench_native import perplexity
from hypothesis import example, given, settings
from hypothesis import strategies as st
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

CONTEXT = 17
VOCAB = 19
PAGE = 3


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-qwen")
    config = {
        "model_type": "qwen2",
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": VOCAB,
        "eos_token_id": 0,
        "max_position_embeddings": CONTEXT,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "num_hidden_layers": 2,
        "intermediate_size": 21,
    }
    (directory / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(501)

    def weights(*shape):
        return rng.normal(0, 0.2, size=shape).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": weights(VOCAB, 16),
        "model.norm.weight": 1 + weights(16),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        tensors[prefix + "input_layernorm.weight"] = 1 + weights(16)
        tensors[prefix + "post_attention_layernorm.weight"] = 1 + weights(16)
        for name, width in [("q", 16), ("k", 8), ("v", 8), ("o", 16)]:
            attention = prefix + f"self_attn.{name}_proj."
            tensors[attention + "weight"] = weights(width, 16)
            if name != "o":
                tensors[attention + "bias"] = weights(width)
        for name in ["gate", "up", "down"]:
            shape = (16, 21) if name == "down" else (21, 16)
            tensors[prefix + f"mlp.{name}_proj.weight"] = weights(*shape)
    save_file(tensors, directory / "model.safetensors")
    return directory


@pytest.fixture(scope="module")
def tiny_model(checkpoint):
    return Model(str(checkpoint), page_size=PAGE)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", 16.5),
        ("num_hidden_layers", 2**32 + 2),
        ("eos_token_id", True),
        ("eos_token_id", -1),
        ("rope_theta", 1e40),
    ],
)
def test_model_rejects_config_values_before_narrowing(checkpoint, tmp_path, field, value):
    config = json.loads((checkpoint / "config.json").read_text())
    config[field] = value
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="invalid .*model"):
        Model(str(tmp_path), page_size=PAGE)


def full_logits(model, tokens):
    return model.step([Input(model.sequence(), tokens, all_logits=True)])[0]


def assert_matches(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=4e-6, rtol=2e-5)


chunk = st.tuples(
    st.lists(st.integers(0, VOCAB - 1), min_size=1, max_size=4),
    st.sampled_from(["all", "last", "none"]),
)
chunks = st.lists(chunk, min_size=1, max_size=4)


@settings(max_examples=32, derandomize=True, deadline=None)
@given(left=chunks, right=chunks)
@example(
    left=[([1, 2], "none"), ([3, 4, 5], "all"), ([6], "last")],
    right=[([7, 8, 9], "last"), ([10], "all")],
)
def test_chunked_mixed_batches_match_isolated_prefill(tiny_model, left, right):
    jobs = [left, right]
    states = [tiny_model.sequence(), tiny_model.sequence()]
    expected = [
        full_logits(tiny_model, [token for tokens, _ in job for token in tokens]) for job in jobs
    ]
    cursors = [0, 0]
    for step in range(max(map(len, jobs))):
        # Reverse slot order between steps so position or cache cannot follow a batch slot.
        order = [i for i in (step % 2, 1 - step % 2) if step < len(jobs[i])]
        batch = []
        for i in order:
            tokens, mode = jobs[i][step]
            batch.append(Input(states[i], tokens, all_logits=mode == "all", logits=mode != "none"))
        for i, actual in zip(order, tiny_model.step(batch), strict=True):
            tokens, mode = jobs[i][step]
            begin, end = cursors[i], cursors[i] + len(tokens)
            rows = {"all": slice(begin, end), "last": slice(end - 1, end), "none": slice(0, 0)}
            assert_matches(actual, expected[i][rows[mode]])
            assert states[i].length == end
            assert states[i].pages == (end + PAGE - 1) // PAGE
            cursors[i] = end


def test_invalid_batch_leaves_committed_prefix_reusable(tiny_model, checkpoint):
    model = tiny_model
    other = Model(str(checkpoint), page_size=PAGE)
    foreign = other.sequence()
    other.step([Input(foreign, [8])])
    first, second = model.sequence(), model.sequence()
    prefix = list(range(CONTEXT - 1))
    model.step([Input(first, prefix, logits=False), Input(second, [2, 3], logits=False)])

    for invalid in [
        Input(foreign, [4]),
        Input(second, []),
        Input(second, [-1]),
        Input(second, [VOCAB]),
        Input(first, [4]),
    ]:
        with pytest.raises(ValueError, match="invalid sequence, tokens or context"):
            model.step([Input(first, [VOCAB - 1]), invalid])
        assert (first.length, first.pages, second.length, second.pages) == (16, 6, 2, 1)

    last, appended = model.step(
        [Input(first, [VOCAB - 1]), Input(second, [7, 11], all_logits=True)]
    )
    assert_matches(last, full_logits(model, prefix + [VOCAB - 1])[-1:])
    assert_matches(appended, full_logits(model, [2, 3, 7, 11])[-2:])
    assert first.length == CONTEXT
    with pytest.raises(ValueError):
        model.step([Input(second, [12]), Input(first, [1])])
    assert second.length == 4
    next_token = model.step([Input(second, [12])])[0]
    assert_matches(next_token, full_logits(model, [2, 3, 7, 11, 12])[-1:])

    continued = other.step([Input(foreign, [4])])[0]
    assert_matches(continued, full_logits(other, [8, 4])[-1:])


def test_concurrent_steps_on_one_sequence_are_serializable(tiny_model):
    model = tiny_model
    shared = model.sequence()
    prefix, left, right = [1, 2], [3, 4, 5], [9, 11]
    model.step([Input(shared, prefix, logits=False)])
    ready = threading.Barrier(2, timeout=5)

    def append(tokens):
        ready.wait()
        return model.step([Input(shared, tokens, all_logits=True)])[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        left_future = pool.submit(append, left)
        right_future = pool.submit(append, right)
        left_out, right_out = left_future.result(timeout=5), right_future.result(timeout=5)

    assert shared.length == len(prefix + left + right)
    final = model.step([Input(shared, [14])])[0]
    left_first = full_logits(model, prefix + left + right + [14])
    right_first = full_logits(model, prefix + right + left + [14])
    # Determine the observed order from the first append's context-sensitive logits,
    # then check both callers' rows and a subsequent read of the combined cache.
    if np.allclose(left_out, left_first[2:5], atol=4e-6, rtol=2e-5):
        assert_matches(right_out, left_first[5:7])
        assert_matches(final, left_first[-1:])
    else:
        assert_matches(right_out, right_first[2:4])
        assert_matches(left_out, right_first[4:7])
        assert_matches(final, right_first[-1:])


@pytest.mark.parametrize(("format_name", "limit"), [("int8", 127), ("int4", 7)])
def test_quantized_decoder_matches_dequantized_checkpoint(checkpoint, tmp_path, format_name, limit):
    group = 5
    tensors = load_file(checkpoint / "model.safetensors")
    for name, tensor in tensors.items():
        if tensor.ndim == 2:
            for begin in range(0, tensor.shape[1], group):
                group_weights = tensor[:, begin : begin + group]
                peak = np.abs(group_weights).max(axis=1, keepdims=True)
                scale = np.where(peak == 0, 1, peak / limit)
                magnitude = np.floor(np.abs(group_weights / scale) + 0.5)
                group_weights[:] = np.copysign(magnitude.clip(0, limit), group_weights) * scale
    (tmp_path / "config.json").write_bytes((checkpoint / "config.json").read_bytes())
    save_file(tensors, tmp_path / "model.safetensors")
    dense = Model(str(tmp_path), page_size=PAGE)
    packed = Model(str(checkpoint), page_size=PAGE, format=format_name, group=group)
    prompt, decode = [1, 15, 3], [VOCAB - 1]
    sequence = packed.sequence()
    prefill = packed.step([Input(sequence, prompt, all_logits=True)])[0]
    continuation = packed.step([Input(sequence, decode)])[0]
    assert_matches(np.concatenate([prefill, continuation]), full_logits(dense, prompt + decode))


def test_perplexity_counts_each_target_and_resets_context_at_document_boundaries(
    tiny_model, tmp_path
):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("a b c d\n\ne\nb d a\n", encoding="utf-8")
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5}))
    tokenizer.pre_tokenizer = Whitespace()
    losses = []
    for inputs, targets in [([1, 2, 3], [2, 3, 4]), ([2, 4], [4, 1])]:
        for row, target in zip(full_logits(tiny_model, inputs), targets, strict=True):
            odds = [math.exp(float(value) - float(row[target])) for value in row]
            losses.append(math.log(math.fsum(odds)))
    value, count = perplexity(tiny_model, tokenizer, corpus)
    assert count == len(losses) == 5
    assert value == pytest.approx(math.exp(math.fsum(losses) / count), rel=1e-7)

    corpus.write_text("\ne\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no next-token targets"):
        perplexity(tiny_model, tokenizer, corpus)
