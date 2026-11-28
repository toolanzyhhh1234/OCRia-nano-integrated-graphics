import argparse
import json
import os
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

SHAPES = {
    "det": {"x": [1, 3, 1600, 1120]},
    "router": {"x": [32, 1, 32, 512]},
    "rec_single": {"x": [1, 1, 32, 256]},
    "rec_batch": {"x": [16, 1, 32, 512]},
    "tablenet": {
        "feats": [1, 64, 68],
        "mask": [1, 64],
        "pairf": [1, 64, 64, 2],
        "image": [1, 1, 96, 96],
        "boxes": [1, 64, 4],
        "valid": [1, 2],
    },
}


_OPENVINO_REGISTERED = False


def make_session(backend: str, path: Path, threads: int, profile_dir: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_dir / f"{path.stem}-{backend}")
    providers = ["CPUExecutionProvider"]
    if backend == "directml":
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Install the directml extra in this Python environment")
        providers.insert(
            0,
            (
                "DmlExecutionProvider",
                {"device_id": "0", "performance_preference": "high_performance"},
            ),
        )
    elif backend.startswith("openvino"):
        import onnxruntime_ep_openvino as openvino_ep

        global _OPENVINO_REGISTERED
        if not _OPENVINO_REGISTERED:
            ort.register_execution_provider_library("openvino_ep", openvino_ep.get_library_path())
            _OPENVINO_REGISTERED = True
        target = openvino_ep.get_ep_name()
        devices = [
            device
            for device in ort.get_ep_devices()
            if device.ep_name == target and device.ep_metadata.get("ov_device") == "GPU"
        ]
        if not devices:
            raise RuntimeError("OpenVINO found no GPU device")
        config = {}
        if backend.endswith("f16"):
            config = {"load_config": json.dumps({"GPU": {"INFERENCE_PRECISION_HINT": "f16"}})}
        options.add_provider_for_devices(devices, config)
        providers = None
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def inputs_for(session, model: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261128)
    result = {}
    for item in session.get_inputs():
        shape = SHAPES[model][item.name]
        dtype = np.float32
        if item.type == "tensor(int64)":
            dtype = np.int64
        elif item.type == "tensor(bool)":
            dtype = np.bool_
        if dtype == np.bool_:
            value = rng.random(shape) > 0.2
        elif dtype == np.int64:
            value = np.asarray(shape, dtype=dtype)
        elif item.name == "mask":
            value = (rng.random(shape) > 0.2).astype(np.float32)
        else:
            value = rng.standard_normal(shape, dtype=np.float32)
        result[item.name] = value
    return result


def profile_providers(session) -> dict[str, int]:
    path = session.end_profiling()
    events = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(events, dict):
        events = events.get("traceEvents", [])
    counts = Counter(
        event.get("args", {}).get("provider")
        for event in events
        if event.get("name", "").endswith("_kernel_time") and event.get("args", {}).get("provider")
    )
    Path(path).unlink()
    return dict(counts)


def compare_outputs(reference: list[np.ndarray], accelerated: list[np.ndarray]) -> list[dict]:
    comparisons = []
    for expected, actual in zip(reference, accelerated, strict=True):
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        if expected.shape != actual.shape:
            comparisons.append({"shape": list(expected.shape), "error": "output shapes differ"})
            continue
        comparison = {"shape": list(expected.shape), "dtype": str(expected.dtype)}
        if np.issubdtype(expected.dtype, np.integer) or expected.dtype == np.bool_:
            comparison["exact_match_fraction"] = float(np.mean(expected == actual))
        else:
            difference = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
            comparison["max_absolute_difference"] = (
                float(np.max(difference)) if difference.size else 0
            )
            comparison["mean_absolute_difference"] = (
                float(np.mean(difference)) if difference.size else 0
            )
            comparison["finite"] = bool(np.all(np.isfinite(actual)))
        comparisons.append(comparison)
    return comparisons


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def run_case(
    backend: str,
    model: str,
    path: Path,
    threads: int,
    warmup: int,
    iterations: int,
    profiles: Path,
) -> dict:
    started = time.perf_counter()
    session = make_session(backend, path, threads, profiles)
    load_seconds = time.perf_counter() - started
    inputs = inputs_for(session, model)
    started = time.perf_counter()
    session.run(None, inputs)
    cold_run_seconds = time.perf_counter() - started
    for _ in range(warmup - 1):
        session.run(None, inputs)
    latencies = []
    outputs = None
    for _ in range(iterations):
        started = time.perf_counter()
        outputs = session.run(None, inputs)
        latencies.append(time.perf_counter() - started)
    return {
        "model": model,
        "model_file": path.name,
        "backend": backend,
        "session_load_seconds": load_seconds,
        "cold_run_seconds": cold_run_seconds,
        "median_latency_ms": statistics.median(latencies) * 1000,
        "mean_latency_ms": statistics.fmean(latencies) * 1000,
        "p95_latency_ms": percentile(latencies, 0.95) * 1000,
        "latencies_ms": [value * 1000 for value in latencies],
        "providers": session.get_providers(),
        "kernel_counts_by_provider": profile_providers(session),
        "_outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", ".")) / "liteparse/models/ocria-nano",
    )
    parser.add_argument("--backends", default="cpu,directml")
    parser.add_argument("--models", default="det,router,rec_single,rec_batch,tablenet")
    parser.add_argument(
        "--recognizer",
        default="rec_latin",
        choices=["rec_latin", "rec_cjk", "rec_rtl", "rec_world"],
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profiles = args.output.parent / "profiles"
    profiles.mkdir(exist_ok=True)
    results = []
    for model in args.models.split(","):
        filename = f"{args.recognizer}.onnx" if model.startswith("rec_") else f"{model}.onnx"
        path = args.model_dir / filename
        for backend in args.backends.split(","):
            started = time.perf_counter()
            result = run_case(
                backend, model, path, args.threads, args.warmup, args.iterations, profiles
            )
            result["elapsed_seconds"] = time.perf_counter() - started
            print(
                f"{model:12s} {backend:14s} {result['median_latency_ms']:8.2f} ms "
                f"load={result['session_load_seconds']:.2f}s {result['kernel_counts_by_provider']}",
                flush=True,
            )
            results.append(result)
    baseline = {
        (result["model"], result["model_file"]): result["_outputs"]
        for result in results
        if result["backend"] == "cpu"
    }
    for result in results:
        outputs = result.pop("_outputs")
        reference = baseline.get((result["model"], result["model_file"]), outputs)
        result["comparison_to_cpu"] = compare_outputs(reference, outputs)
    report = {
        "platform": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "machine": platform.machine(),
        },
        "settings": {
            "threads": args.threads,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "recognizer": args.recognizer,
        },
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
