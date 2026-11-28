import argparse
import hashlib
import json
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def percentage(current: float, baseline: float) -> float:
    return (current / baseline - 1) * 100


def performance_rows(performance: dict) -> dict:
    rows = {}
    for mode, report in performance.items():
        steady = report["steady_state"]
        telemetry = report["telemetry"]
        power = report["power"]
        rows[mode] = {
            "sampled_pages": steady["pages"],
            "cold_first_page_seconds": report["cold_first_page_seconds"],
            "mean_page_latency_seconds": steady["mean_page_latency_seconds"],
            "median_page_latency_seconds": steady["median_page_latency_seconds"],
            "p95_page_latency_seconds": steady["p95_page_latency_seconds"],
            "pages_per_second": steady["pages_per_second"],
            "process_cpu_seconds": steady["process_cpu_seconds"],
            "peak_working_set_mib": steady["peak_working_set_mib"],
            "average_process_gpu_utilisation_percent": telemetry[
                "average_process_gpu_utilisation_percent"
            ],
            "peak_process_gpu_utilisation_percent": telemetry[
                "peak_process_gpu_utilisation_percent"
            ],
            "active_package_watts": power["active_package_watts"],
            "idle_package_watts": power["idle_package_watts"],
            "active_package_joules_per_page": power["active_package_joules_per_page"],
            "incremental_package_joules_per_page": power["incremental_package_joules_per_page"],
            "power_samples": power["samples"],
            "idle_power_samples": power["idle_samples"],
            "deterministic_within_backend": report["deterministic_within_backend"],
            "output_sha256_by_page": {
                row["id"]: row["output_sha256"]
                for row in report["measurements"]
                if row["repetition"] == 0
            },
        }
    return rows


def quality_parity(quality: dict, results: Path) -> dict:
    files = {}
    for mode in quality:
        directory = results / f"final-{mode}-quality"
        files[mode] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.glob("*.md")
        }
    comparison = {}
    for mode, outputs in files.items():
        base = files["cpu"]
        comparison[mode] = {
            "total_pages": len(base),
            "byte_identical_pages": sum(
                outputs.get(name) == digest for name, digest in base.items()
            ),
            "maximum_absolute_page_score_difference": max(
                abs(
                    current_page["metrics"]["text_next_score"]
                    - baseline["metrics"]["text_next_score"]
                )
                for current_page, baseline in zip(
                    quality[mode]["cases"], quality["cpu"]["cases"], strict=True
                )
            ),
        }
    return comparison


def build_summary() -> dict:
    results = Path("results")
    performance = {
        mode: read(results / f"perf-{mode}.json") for mode in ("cpu", "hybrid", "directml")
    }
    quality = {
        mode: read(results / f"final-{mode}-quality/quality.json")
        for mode in ("cpu", "hybrid", "directml")
    }
    for record in quality.values():
        record["native_extension"] = str(Path(record["native_extension"]).relative_to(Path.cwd()))
        record["cases"] = [
            {
                "id": case["id"],
                "category": case["category"],
                "metrics": case["metrics"],
                "latency_seconds": case["latency_seconds"],
            }
            for case in record["cases"]
        ]
    performance_rows_result = performance_rows(performance)
    return {
        "hardware": {
            "cpu": "11th Gen Intel Core i7-11390H (4 cores, 8 logical processors)",
            "gpu": "Intel Iris Xe Graphics (96 EUs, integrated)",
            "driver": "32.0.101.7077",
            "ram_gib": 31.7,
            "discrete_gpu": "Not present; no discrete-GPU speed or power measurement made",
        },
        "model": "OCRia-nano-1 v1.0.0 via LiteParse 2.21.4",
        "runtime": "ONNX Runtime DirectML 1.24.4 for all performance modes",
        "performance": performance_rows_result,
        "hybrid_vs_cpu": {
            key: percentage(
                performance_rows_result["hybrid"][key], performance_rows_result["cpu"][key]
            )
            for key in (
                "mean_page_latency_seconds",
                "p95_page_latency_seconds",
                "pages_per_second",
                "process_cpu_seconds",
                "peak_working_set_mib",
                "active_package_watts",
                "active_package_joules_per_page",
                "incremental_package_joules_per_page",
            )
        },
        "directml_vs_cpu": {
            key: percentage(
                performance_rows_result["directml"][key], performance_rows_result["cpu"][key]
            )
            for key in (
                "mean_page_latency_seconds",
                "process_cpu_seconds",
                "peak_working_set_mib",
                "active_package_watts",
                "active_package_joules_per_page",
            )
        },
        "quality": quality,
        "quality_output_parity": quality_parity(quality, results),
        "performance_output_parity": {
            mode: {
                "total_pages": len(rows["output_sha256_by_page"]),
                "byte_identical_pages": sum(
                    digest == performance_rows_result["cpu"]["output_sha256_by_page"].get(page)
                    for page, digest in rows["output_sha256_by_page"].items()
                ),
            }
            for mode, rows in performance_rows_result.items()
        },
    }


def markdown(summary: dict) -> str:
    perf = summary["performance"]
    delta = summary["hybrid_vs_cpu"]
    mode_rows = []
    for mode, name in (
        ("cpu", "CPU only"),
        ("hybrid", "Hybrid: detector on Iris Xe"),
        ("directml", "All models prefer DirectML"),
    ):
        row = perf[mode]
        mode_rows.append(
            f"| {name} | {row['sampled_pages']} | "
            f"{row['mean_page_latency_seconds']:.3f} | "
            f"{row['p95_page_latency_seconds']:.3f} | "
            f"{row['process_cpu_seconds']:.2f} | "
            f"{row['peak_working_set_mib']:.0f} | "
            f"{row['average_process_gpu_utilisation_percent']:.2f}% | "
            f"{row['active_package_watts']:.2f} | "
            f"{row['active_package_joules_per_page']:.2f} |"
        )
    quality_rows = []
    for category in sorted(summary["quality"]["cpu"]["summary"]["by_category"]):
        row = summary["quality"]["cpu"]["summary"]["by_category"][category]
        quality_rows.append(
            f"| {category.removeprefix('text_').replace('handwritting', 'handwriting')} | {row['pages']} | "
            f"{row['text_next_score']:.1f} | {row['text_recall'] * 100:.1f}% | "
            f"{row['micro_cer'] * 100:.1f}% |"
        )
    parity = summary["quality_output_parity"]["hybrid"]
    return "\n".join(
        [
            "# OCRia-nano-1 iGPU evaluation — 28 November 2026",
            "",
            "## Verdict",
            "",
            "Use **hybrid detector offload**, not DirectML for every model. "
            "On this Iris Xe laptop, hybrid slightly lowers latency and CPU work while "
            "increasing memory use and leaving package energy approximately unchanged.",
            "",
            f"Hybrid mean latency changes by **{delta['mean_page_latency_seconds']:+.1f}%**, "
            f"process CPU time by **{delta['process_cpu_seconds']:+.1f}%**, "
            f"peak working set by **{delta['peak_working_set_mib']:+.1f}%**, and "
            f"active package energy per page by **{delta['active_package_joules_per_page']:+.1f}%**. "
            "These differences come from one controlled per-mode run and are not replicated across machines or operating conditions.",
            "",
            "The quality gate is acceptable only for **ordinary printed text**, not as a "
            "replacement for a general parser of complex layouts, all languages or handwriting.",
            "",
            "## Hardware and protocol",
            "",
            f"- **CPU:** {summary['hardware']['cpu']}",
            f"- **iGPU:** {summary['hardware']['gpu']}; driver {summary['hardware']['driver']}",
            "- **OS/runtime:** Windows 11 26200; ONNX Runtime DirectML 1.24.4 for every mode",
            "- Performance: eight preselected printed/scanned pages, eight repetitions CPU/hybrid, "
            "three repetitions all-DirectML; one worker; warm steady state reported separately from cold start.",
            "- Telemetry: process CPU time, peak Windows working set, 100 ms GPU Engine counters, "
            "1 Hz PowerJoular 2.0.0-rc-1 RAPL package power with a five-second idle baseline.",
            "- **Power scope:** CPU package including iGPU. Excludes display, SSD and bluetooth/Wi-Fi. "
            "Not external wall power. Idle subtracted energy depends on the idle measurement.",
            "- **No discrete GPU is installed.** This is an iGPU-versus-CPU comparison, not iGPU versus dGPU.",
            "",
            "## Performance",
            "",
            "| Mode | Timed pages | Mean s/page | P95 s/page | Process CPU s | Peak MiB | Mean process GPU | Package W | Package J/page |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *mode_rows,
            "",
            "PowerJoular idle-subtracted package energy is recorded in `latest.json`, but not used "
            "as the primary comparison because idle package power varies between trials.",
            "",
            "## Quality (32 stratified ParseBench-2 text pages)",
            "",
            "The original text layer is removed by rendering every page to a 250 dpi PNG before "
            "parsing. Text score uses ParseBench 2.2.4 `text_next`; CER is reading-order sensitive. "
            "These are fixed 32-page diagnostics, not the full 4,317-page leaderboard result.",
            "",
            "| Category | Pages | Text score /100 | Text recall | Micro CER |",
            "|---|---:|---:|---:|---:|",
            *quality_rows,
            "",
            f"Hybrid and CPU produced byte-identical Markdown on **{parity['byte_identical_pages']}/"
            f"{parity['total_pages']}** quality pages. All-model DirectML changed some outputs; "
            "its full metrics are in `latest.json` and are not assumed to be bit exact.",
            "",
            "## Raw evidence",
            "",
            "- `results/final-{cpu,hybrid,directml}-quality/quality.json` — per-page quality and output",
            "- `results/perf-{cpu,hybrid,directml}.json` — per-page latency, deterministic hashes, GPU telemetry and RAPL summaries",
            "- `results/perf-*-power.csv` — 1 Hz package-power samples",
            "- `results/model-{directml-validated,openvino-f16}.json` — model microbenchmarks and operator placements",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/latest.json"))
    args = parser.parse_args()
    summary = build_summary()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    print(f"Wrote {args.output} and {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
