import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import psutil

from ocria_igpu.model_bench import percentile
from ocria_igpu.power import PowerJoularMonitor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/quality-v1/manifest.json"))
    parser.add_argument("--device", choices=["cpu", "hybrid", "directml"], required=True)
    parser.add_argument("--ort-dylib", type=Path)
    parser.add_argument("--powerjoular", type=Path)
    parser.add_argument("--idle-seconds", type=float, default=5)
    parser.add_argument("--categories", default="text_simple,text_ocr")
    parser.add_argument("--case-limit", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    if args.ort_dylib:
        os.environ["ORT_DYLIB_PATH"] = str(args.ort_dylib.resolve())
    os.environ["OCRIA_ORT_DEVICE"] = args.device
    from liteparse import LiteParse

    telemetry_module = None
    if os.name == "nt":
        from ocria_igpu import telemetry as telemetry_module

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    categories = set(args.categories.split(","))
    cases = [case for case in manifest["cases"] if case["category"] in categories][
        : args.case_limit
    ]
    if not cases:
        raise RuntimeError("The filter selected no benchmark pages")
    project = args.manifest.parent.parent.parent
    process = psutil.Process()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    texts_dir = args.output.parent / f"{args.output.stem}-text"
    texts_dir.mkdir(exist_ok=True)

    cold_started = time.perf_counter()
    parser = LiteParse(
        ocr_backend="ocria-nano",
        ocr_enabled=True,
        ocr_failure_fatal=True,
        output_format="markdown",
        image_mode="off",
        num_workers=1,
    )
    parser.parse(str(project / cases[0]["image"]))
    cold_seconds = time.perf_counter() - cold_started
    for case in cases[1:2]:
        parser.parse(str(project / case["image"]))

    power_monitor = None
    if args.powerjoular:
        power_monitor = PowerJoularMonitor(
            args.powerjoular, args.output.parent / f"{args.output.stem}-power.csv"
        )
        power_monitor.start()
        time.sleep(args.idle_seconds)
    monitor = telemetry_module.WindowsTelemetry() if telemetry_module else None
    if monitor:
        monitor.start()
    wall_started = time.time()
    cpu_start = process.cpu_times()
    started = time.perf_counter()
    measurements = []
    outputs = {}
    for repetition in range(args.repeats):
        for case in cases:
            image = project / case["image"]
            page_started = time.perf_counter()
            result = parser.parse(str(image))
            if not result.text.strip():
                raise RuntimeError(f"Expected printed text but OCR returned none for {case['id']}")
            latency = time.perf_counter() - page_started
            digest = hashlib.sha256(result.text.encode("utf-8")).hexdigest()
            measurements.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "repetition": repetition,
                    "latency_seconds": latency,
                    "output_sha256": digest,
                }
            )
            outputs.setdefault(case["id"], set()).add(digest)
            if repetition == 0:
                (texts_dir / f"{case['id'].replace('/', '__')}.md").write_text(
                    result.text, encoding="utf-8"
                )
            print(
                f"{args.device:8s} {repetition + 1}/{args.repeats} {case['id']}: {latency:.3f}s",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    wall_ended = time.time()
    cpu_end = process.cpu_times()
    cpu_seconds = (cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)
    telemetry = monitor.stop() if monitor else None
    power = power_monitor.stop(wall_started, wall_ended) if power_monitor else None
    if power and power.get("available"):
        power["active_package_joules_per_page"] = power["active_package_joules"] / len(measurements)
        if power["incremental_package_joules"] is not None:
            power["incremental_package_joules_per_page"] = power[
                "incremental_package_joules"
            ] / len(measurements)
    latencies = [row["latency_seconds"] for row in measurements]
    report = {
        "model": "OCRia-nano-1@1.0.0",
        "pipeline": "LiteParse 2.21.4 + local DirectML provider patch",
        "device": args.device,
        "onnxruntime_library": str(args.ort_dylib) if args.ort_dylib else "bundled",
        "platform": {
            "system": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "settings": {
            "repeats": args.repeats,
            "pages": [case["id"] for case in cases],
            "workers": 1,
            "categories": sorted(categories),
        },
        "cold_first_page_seconds": cold_seconds,
        "steady_state": {
            "pages": len(measurements),
            "elapsed_seconds": elapsed,
            "median_page_latency_seconds": statistics.median(latencies),
            "mean_page_latency_seconds": statistics.fmean(latencies),
            "p95_page_latency_seconds": percentile(latencies, 0.95),
            "pages_per_second": len(measurements) / elapsed,
            "process_cpu_seconds": cpu_seconds,
            "mean_cpu_utilisation_one_core_equivalent": cpu_seconds / elapsed * 100,
            "mean_cpu_utilisation_all_logical_cores": (
                cpu_seconds / elapsed / (os.cpu_count() or 1) * 100
            ),
            "peak_working_set_mib": process.memory_info().peak_wset / 2**20,
        },
        "deterministic_within_backend": all(len(hashes) == 1 for hashes in outputs.values()),
        "telemetry": telemetry,
        "power": power,
        "measurements": measurements,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["steady_state"], indent=2))
    return report


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
