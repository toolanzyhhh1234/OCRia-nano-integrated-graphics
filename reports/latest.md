# OCRia-nano-1 iGPU evaluation — 28 November 2026

## Verdict

Use **hybrid detector offload**, not DirectML for every model. On this Iris Xe laptop, hybrid slightly lowers latency and CPU work while increasing memory use and leaving package energy approximately unchanged.

Hybrid mean latency changes by **-2.2%**, process CPU time by **-16.5%**, peak working set by **+49.5%**, and active package energy per page by **-0.8%**. These differences come from one controlled per-mode run and are not replicated across machines or operating conditions.

The quality gate is acceptable only for **ordinary printed text**, not as a replacement for a general parser of complex layouts, all languages or handwriting.

## Hardware and protocol

- **CPU:** 11th Gen Intel Core i7-11390H (4 cores, 8 logical processors)
- **iGPU:** Intel Iris Xe Graphics (96 EUs, integrated); driver 32.0.101.7077
- **OS/runtime:** Windows 11 26200; ONNX Runtime DirectML 1.24.4 for every mode
- Performance: eight preselected printed/scanned pages, eight repetitions CPU/hybrid, three repetitions all-DirectML; one worker; warm steady state reported separately from cold start.
- Telemetry: process CPU time, peak Windows working set, 100 ms GPU Engine counters, 1 Hz PowerJoular 2.0.0-rc-1 RAPL package power with a five-second idle baseline.
- **Power scope:** CPU package including iGPU. Excludes display, SSD and bluetooth/Wi-Fi. Not external wall power. Idle subtracted energy depends on the idle measurement.
- **No discrete GPU is installed.** This is an iGPU-versus-CPU comparison, not iGPU versus dGPU.

## Performance

| Mode | Timed pages | Mean s/page | P95 s/page | Process CPU s | Peak MiB | Mean process GPU | Package W | Package J/page |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU only | 64 | 1.149 | 1.437 | 103.83 | 520 | 0.00% | 20.68 | 23.77 |
| Hybrid: detector on Iris Xe | 64 | 1.124 | 1.466 | 86.72 | 777 | 4.40% | 20.98 | 23.59 |
| All models prefer DirectML | 24 | 2.709 | 3.876 | 30.75 | 1260 | 43.25% | 23.55 | 63.83 |

PowerJoular idle-subtracted package energy is recorded in `latest.json`, but not used as the primary comparison because idle package power varies between trials.

## Quality (32 stratified ParseBench-2 text pages)

The original text layer is removed by rendering every page to a 250 dpi PNG before parsing. Text score uses ParseBench 2.2.4 `text_next`; CER is reading-order sensitive. These are fixed 32-page diagnostics, not the full 4,317-page leaderboard result.

| Category | Pages | Text score /100 | Text recall | Micro CER |
|---|---:|---:|---:|---:|
| dense | 4 | 42.7 | 94.2% | 19.4% |
| handwriting | 4 | 1.5 | 51.7% | 41.9% |
| misc | 4 | 42.2 | 85.9% | 26.0% |
| multicolumns | 4 | 37.3 | 96.2% | 10.6% |
| multilang | 4 | 27.0 | 67.4% | 25.9% |
| ocr | 4 | 41.1 | 92.1% | 12.0% |
| simple | 4 | 83.2 | 98.5% | 3.5% |
| sparse | 4 | 19.8 | 22.2% | 82.9% |

Hybrid and CPU produced byte-identical Markdown on **32/32** quality pages. All-model DirectML changed some outputs; its full metrics are in `latest.json` and are not assumed to be bit exact.

## Raw evidence

- `results/final-{cpu,hybrid,directml}-quality/quality.json` — per-page quality and output
- `results/perf-{cpu,hybrid,directml}.json` — per-page latency, deterministic hashes, GPU telemetry and RAPL summaries
- `results/perf-*-power.csv` — 1 Hz package-power samples
- `results/model-{directml-validated,openvino-f16}.json` — model microbenchmarks and operator placements
