import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from bench_http import Sample, complete, decode_cohort_rate


def test_comparator_checks_archive(tmp_path):
    scripts = tmp_path / "scripts"
    commands = tmp_path / "bin"
    scripts.mkdir()
    commands.mkdir()
    source = Path(__file__).resolve().parents[1] / "scripts" / "prepare-llama.sh"
    script = shutil.copy(source, scripts)
    curl = commands / "curl"
    curl.write_text('#!/bin/bash\nprintf "corrupted archive" > "${@: -1}"\n')
    curl.chmod(0o755)
    tar = commands / "tar"
    tar.write_text("#!/bin/bash\ntouch extraction-attempted\n")
    tar.chmod(0o755)

    result = subprocess.run(
        ["bash", script, "cpu"],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}"},
        timeout=10,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "archive checksum mismatch" in result.stderr
    assert not (tmp_path / "extraction-attempted").exists()
    assert not list((tmp_path / "deps").iterdir())


@pytest.mark.parametrize("engine", ["llama", "vllm"])
def test_benchmark_checks_token_counts(engine):
    async def run(output):
        def response(request):
            body = json.loads(request.content)
            assert body["prompt"] == [9, 10, 11, 12]
            assert body["ignore_eos"]
            if engine == "llama":
                assert request.url.path == "/completion"
                assert not body["cache_prompt"]
                chunks = [
                    {"content": "Test"},
                    {"content": "", "timings": {"prompt_n": 4, "predicted_n": 2}},
                ]
            else:
                assert request.url.path == "/v1/completions"
                assert body["stream_options"]["include_usage"]
                chunks = [
                    {"choices": [{"text": "Test"}]},
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                    },
                ]
            data = "".join(f"data: {json.dumps(item)}\n\n" for item in chunks)
            return httpx.Response(
                200, text=data if engine == "llama" else data + "data: [DONE]\n\n"
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(response), base_url="http://benchmark.test"
        ) as client:
            return await complete(
                client, engine, [9, 10, 11, 12], output, "qwen2.5-0.5b"
            )

    observed = asyncio.run(run(2))
    assert observed.first <= observed.last
    with pytest.raises(RuntimeError, match="expected 4/3 tokens, got"):
        asyncio.run(run(3))


@pytest.mark.parametrize("engine", ["native", "vllm"])
def test_benchmark_requires_done(engine):
    async def run():
        chunks = [
            {"choices": [{"text": "First"}]},
            {"choices": [{"text": " second", "finish_reason": "length"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
        ]
        data = "".join(f"data: {json.dumps(item)}\n\n" for item in chunks)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text=data)),
            base_url="http://benchmark.test",
        ) as client:
            return await complete(client, engine, [9, 10, 11, 12], 2, "qwen2.5-0.5b")

    with pytest.raises(
        RuntimeError, match=rf"{engine}: response ended before \[DONE\]"
    ):
        asyncio.run(run())


def test_decode_rate_requires_interval():
    with pytest.raises(RuntimeError, match="nonzero interval"):
        decode_cohort_rate([Sample(1.0, 1.0)], output=3)
    assert decode_cohort_rate([Sample(1.0, 2.0), Sample(1.5, 3.0)], output=3) == 2.0
