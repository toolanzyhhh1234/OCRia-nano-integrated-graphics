import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT / "data/quality-v1/images/text__text_simple__motivational/page_1.png"
CODE = """import json, liteparse._liteparse as native
from liteparse import LiteParse
r = LiteParse(ocr_backend='ocria-nano', ocr_enabled=True, ocr_failure_fatal=True, num_workers=1).parse(r'data/quality-v1/images/text__text_simple__motivational/page_1.png')
import hashlib
print(json.dumps({'text_sha256': hashlib.sha256(r.text.encode()).hexdigest(), 'characters': len(r.text), 'native_extension': native.__file__}))
"""


def invoke(mode: str) -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment["OCRIA_ORT_DEVICE"] = mode
    environment["OCRIA_ORT_DEBUG"] = "1"
    environment["OCRIA_IGPU_TEST_NATIVE"] = "1"
    library = (
        Path(sys.executable).parent.parent / "Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
    )
    if library.exists():
        environment["ORT_DYLIB_PATH"] = str(library)
    return subprocess.run(
        [sys.executable, "-c", CODE],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )


def require_native_setup() -> None:
    if not SAMPLE.exists():
        pytest.skip("Run ocria-igpu prepare-data first")
    if os.environ.get("OCRIA_IGPU_TEST_NATIVE") != "1":
        pytest.skip("Set OCRIA_IGPU_TEST_NATIVE=1 for native GPU integration tests")


def test_hybrid_provider_matches_cpu_output_and_logs_detector_offload():
    require_native_setup()
    cpu = invoke("cpu")
    hybrid = invoke("hybrid")
    assert cpu.returncode == 0, cpu.stderr
    assert hybrid.returncode == 0, hybrid.stderr
    cpu_result = json.loads(cpu.stdout)
    hybrid_result = json.loads(hybrid.stdout)
    assert cpu_result["characters"] > 1000
    assert hybrid_result["text_sha256"] == cpu_result["text_sha256"]
    assert "native\\liteparse" in hybrid_result["native_extension"].replace("/", "\\")
    assert "det.onnx: DirectML" in hybrid.stderr
    assert "router.onnx: CPU" in hybrid.stderr
    assert "rec_latin.onnx: CPU" in hybrid.stderr
    assert "det.onnx: CPU" in cpu.stderr


def test_invalid_provider_fails_instead_of_running_unconfigured():
    require_native_setup()
    result = invoke("invalid")
    assert result.returncode != 0
    assert "unsupported OCRIA_ORT_DEVICE" in result.stderr
