import os
from pathlib import Path

import numpy as np
import pytest
import torch
from _engine import Input, Model, Operators
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

MODEL_DIR = Path("models/qwen2.5-0.5b")
BACKEND = os.getenv("IE_TEST_BACKEND", "cpu")


@pytest.fixture(scope="module")
def reference():
    torch.set_num_threads(4)
    return AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()


@pytest.fixture(scope="module")
def model():
    return Model(str(MODEL_DIR), backend=BACKEND, page_size=4)


@pytest.fixture
def ops():
    return Operators(BACKEND)


def assert_operator(actual, expected, atol=2e-5, rtol=2e-5):
    torch.testing.assert_close(torch.from_numpy(actual), expected, atol=atol, rtol=rtol)


def test_rms_norm(ops):
    rng = torch.Generator().manual_seed(41)
    x = torch.randn(3, 897, generator=rng) * 10
    x[0].zero_()
    weight = torch.randn(897, generator=rng)
    expected = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight
    assert_operator(ops.norm(x, weight, 1e-6), expected)


@pytest.mark.parametrize("position", [0, 113, 32767])
def test_rope(ops, position):
    x = torch.randn(14, 64, generator=torch.Generator().manual_seed(12))
    a, b = x.chunk(2, dim=-1)
    angles = position * (
        1_000_000 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    )
    expected = x * angles.cos().repeat(2) + torch.cat(
        (-b, a), dim=-1
    ) * angles.sin().repeat(2)
    assert_operator(ops.rope(x, 64, position, 1_000_000), expected.float())


@pytest.mark.parametrize("size", [1, 33, 513])
def test_stable_softmax(ops, size):
    x = torch.randn(size, generator=torch.Generator().manual_seed(84)) * 5 + 1000
    assert_operator(ops.softmax(x), x.softmax(dim=-1))


@pytest.mark.parametrize("dim", [32, 64, 128])
@pytest.mark.parametrize("length", [1, 17, 65])
@pytest.mark.parametrize("tiled", [False, True])
def test_grouped_attention(ops, tiled, length, dim):
    rng = torch.Generator().manual_seed(92)
    q = torch.randn(6, dim, generator=rng) * 8
    keys = torch.randn(length, 2, dim, generator=rng) * 8
    values = torch.randn(length, 2, dim, generator=rng)
    k = keys.transpose(0, 1).repeat_interleave(3, dim=0)
    v = values.transpose(0, 1).repeat_interleave(3, dim=0)
    expected = torch.nn.functional.scaled_dot_product_attention(q[:, None, :], k, v)[
        :, 0
    ]
    assert_operator(
        ops.attention(q, keys, values, 2, dim, tiled), expected, atol=6e-5, rtol=6e-5
    )


def dequantized_reference(weight, group, bits):
    parts = []
    limit = 2 ** (bits - 1) - 1
    for part in weight.split(group, dim=1):
        step = part.abs().amax(dim=1, keepdim=True) / limit
        step = torch.where(step == 0, 1.0, step)
        scaled = part / step
        quantized = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
        parts.append(quantized.clamp(-limit, limit) * step)
    return torch.cat(parts, dim=1)


@pytest.mark.parametrize("format_name", ["fp32", "int8", "int4"])
@pytest.mark.parametrize("batch", [1, 3])
def test_linear(ops, format_name, batch):
    rng = torch.Generator().manual_seed(64)
    x = torch.randn(batch, 71, generator=rng)
    w = torch.randn(69, 71, generator=rng)
    w[0, :13].zero_()
    bias = torch.randn(69, generator=rng)
    expected_w = (
        w
        if format_name == "fp32"
        else dequantized_reference(w, 13, int(format_name[3:]))
    )
    expected = torch.nn.functional.linear(x, expected_w, bias)
    assert_operator(ops.linear(x, w, bias, format_name, 13), expected, atol=5e-5)


def assert_logits(actual, expected):
    delta = np.abs(actual - expected)
    peak = float(delta.max())
    mean = float(delta.mean())
    print(f"logit delta maximum={peak:.8f} mean={mean:.8f} count={delta.size}")
    assert np.isfinite(actual).all()
    assert peak <= (0.025 if BACKEND == "cuda" else 0.002)
    assert mean <= (0.0025 if BACKEND == "cuda" else 0.0002)
    np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))


@torch.inference_mode()
def test_qwen_logits_prefill_decode_and_mixed_batch(model, reference):
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    a = tokenizer.encode(
        "The inference engine completes a sequence one token at a time."
    ).ids
    b = tokenizer.encode("中文と日本語. Café déjà vu.").ids
    targets = [reference(torch.tensor([tokens])).logits[0].numpy() for tokens in (a, b)]
    first, second = model.sequence(), model.sequence()
    assert model.step([Input(first, a[:3], logits=False)])[0].shape == (0, model.vocab)
    with pytest.raises(ValueError):
        model.step([Input(first, a[3:4]), Input(first, a[4:5])])
    with pytest.raises(ValueError):
        model.step([Input(first, a[3:4]), Input(second, [model.vocab])])
    assert first.length == 3 and second.length == 0
    prefill_a, prefix_b = model.step(
        [
            Input(first, a[3:-1], all_logits=True),
            Input(second, b[:4], all_logits=True),
        ]
    )
    assert_logits(prefill_a, targets[0][3:-1])
    assert_logits(prefix_b, targets[1][:4])
    decode_a, prefill_b = model.step(
        [
            Input(first, a[-1:]),
            Input(second, b[4:], all_logits=True),
        ]
    )
    assert_logits(decode_a, targets[0][-1:])
    assert_logits(prefill_b, targets[1][4:])
    assert first.length == len(a)
    assert first.pages == (len(a) + 3) // 4
    assert first.bytes == first.pages * 4 * 24 * 2 * 128 * 4
    assert second.length == len(b)


@pytest.mark.parametrize("format_name", ["int8", "int4"])
def test_quantized_model_generates_finite_logits(format_name):
    quantized = Model(str(MODEL_DIR), backend=BACKEND, format=format_name)
    ids = [785, 3788, 374]
    result = quantized.step([Input(quantized.sequence(), ids)])[0]
    assert result.shape == (1, quantized.vocab)
    assert np.isfinite(result).all()
    assert quantized.weight_bytes < (600 if format_name == "int8" else 300) * 1024**2
