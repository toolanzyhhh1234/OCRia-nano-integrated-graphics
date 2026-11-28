# OCRia-nano integrated-graphics evaluation

A working DirectML version of **OCRia-nano-1 v1.0.0**, plus its full quality, performance and power evaluation. The implementation preserves the complete seven-model LiteParse 2.21.4 pipeline; it does not replace OCR with a different recogniser.

**Measured verdict:** use **hybrid mode** on this Intel Iris Xe laptop. The detector runs on the iGPU; the router, all four recognisers and LayoutNet stay on CPU. DirectML for every model is available but substantially slower here.

See **[the full measured report](reports/latest.md)** and its **[complete metrics](reports/latest.json)**.

## Results on the supplied laptop

Intel i7-11390H (4 cores/8 threads), Intel Iris Xe (96 EUs), 32 GiB RAM, Windows 11 26200, ONNX Runtime DirectML 1.24.4.

| Mode | Mean latency | Process CPU time | Peak memory | Package power |
|---|---:|---:|---:|---:|
| CPU | 1.149 s/page | 103.83 CPU-s | 520 MiB | 20.68 W |
| Hybrid | 1.124 s/page | 86.72 CPU-s | 777 MiB | 20.98 W |
| All-model DirectML | 2.709 s/page | 30.75 CPU-s | 1260 MiB | 23.55 W |

Hybrid therefore reduces mean latency **2.2%** and CPU time **16.5%**, at the cost of **49.5% more peak memory**. Package energy per page changes by only **-0.8%**, so a power saving is **not established**. Tail latency is not improved (P95: 1.437 s CPU versus 1.466 s hybrid). Cold-start figures are recorded separately in the report.

There is **no discrete GPU in this machine**. These are CPU-versus-iGPU results, not iGPU-versus-dGPU benchmarks. The DirectML provider accepts a device ID for a different Windows machine, but discrete GPU power would require a separate sensor such as NVML.

## Quality gate

The evaluation uses 32 stratified pages from ParseBench-2 v2.07 (four per text category). Every page is rendered to 250 dpi PNG before parsing, eliminating the original PDF text layer. Text scores use ParseBench 2.2.4's `text_next`; CER is sensitive to reading order.

| Category | Pages | Text score /100 | Text recall | Micro CER |
|---|---:|---:|---:|---:|
| Simple printed text | 4 | 83.2 | 98.5% | 3.49% |
| Scanned/OCR | 4 | 41.1 | 92.1% | 11.95% |
| Dense | 4 | 42.7 | 94.2% | 19.42% |
| Handwriting | 4 | 1.5 | 51.7% | 41.86% |

The implementation is recommended only for **ordinary printed pages**, not complex layouts, difficult multilingual content or handwriting. Do not treat the sampled scores as full leaderboard results: they are diagnostics over 32 pages, not all 4,317 ParseBench-2 cases. Validate your own representative documents before production use.

Hybrid produced byte-identical Markdown to the patched CPU baseline on **32/32 quality pages**. Full DirectML changes some outputs and is not assumed to be bit exact.

## Build and use (Windows)

### Prerequisites

- Windows 10/11 and a DirectML-capable GPU (tested only with Intel Iris Xe)
- Python 3.10+ and `uv` (tested with Python 3.12.8, uv 0.13.4)
- Rust stable (tested with 1.100.1)
- Visual Studio 2022 Build Tools with the **Desktop development with C++** workload
- Maturin, installed through the project development dependencies below

The native patched source is already under `native/liteparse` (upstream revision `a31fa0ee654f76d1ec5349c9113acdff5977c971`). No separate upstream checkout is needed.

```bat
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[directml,dev]"
scripts\build-directml.cmd
.venv\Scripts\lit.exe models pull ocria-nano
```

The build script uses the standard Build Tools installation location. Build from `native/liteparse/packages/python`, not directly from the Rust manifest: the package metadata determines that `liteparse._liteparse` is replaced correctly. CPU-only fallback remains available in every mode; an explicitly requested DirectML backend without compiled support or a suitable device errors rather than silently remaining CPU-only. Unsupported individual ONNX operations may still fall back to CPU.

### Run OCR on the iGPU

PowerShell:

```powershell
$env:OCRIA_ORT_DEVICE = "hybrid"
$env:ORT_DYLIB_PATH = (Resolve-Path ".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll").Path
$env:OCRIA_ORT_DEBUG = "1"  # Optional per-model provider log
.venv\Scripts\lit.exe parse .\document.pdf --ocr-backend ocria-nano
```

Python:

```python
import os

os.environ["OCRIA_ORT_DEVICE"] = "hybrid"
os.environ["ORT_DYLIB_PATH"] = r".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"

from liteparse import LiteParse

parser = LiteParse(ocr_backend="ocria-nano", ocr_enabled=True)
result = parser.parse("document.pdf")
print(result.text)
```

Set `OCRIA_ORT_DEBUG` before constructing the parser; the log should show `det.onnx: DirectML` and CPU for the remaining models. Provider mode must be chosen before models initialise because the OCR engine is cached per process.

Configuration:

| Variable | Effect |
|---|---|
| `OCRIA_ORT_DEVICE=cpu` | CPU for every model (default) |
| `OCRIA_ORT_DEVICE=hybrid` | DirectML for `det.onnx`; CPU for the other models; **recommended** |
| `OCRIA_ORT_DEVICE=directml` | Prefer DirectML for every model; available but slow here |
| `OCRIA_ORT_DEVICE_ID=0` | Optional DirectML device index |
| `ORT_DYLIB_PATH` | Exact DirectML ONNX Runtime DLL; normally a pinned, tested version |
| `OCRIA_ORT_DEBUG=1` | Print selected provider for each model |
| `OCRIA_IGPU_TEST_NATIVE=1` | Opt in to the native integration tests |

CPU mode does not use DirectML for model execution, even when using the DirectML-enabled runtime package.

## Reproduce the evaluation

All commands run from the project root. Benchmark outputs and input documents stay local under `results/` and `data/`.

```powershell
.venv\Scripts\ocria-igpu.exe prepare-data --per-category 4 --seed 20261128

.venv\Scripts\python.exe -m ocria_igpu.quality --device cpu `
  --ort-dylib .venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll `
  --output results\final-cpu-quality

.venv\Scripts\python.exe -m ocria_igpu.quality --device hybrid `
  --ort-dylib .venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll `
  --output results\final-hybrid-quality
```

The dataset sample is selected deterministically and pinned to commit `7db3b2727d237b3b08f7fdfc80380a45c6d9e3f7` (`v2.07`). No API key is required for the public dataset; Hugging Face can rate-limit unauthenticated downloads.

### Performance and power

Power telemetry is optional. These results use the portable **PowerJoular 2.0.0-rc-1** executable at `tools\PowerJoular\powerjoular.exe`; install it from [the official release](https://github.com/joular/powerjoular/releases/tag/2.0.0-rc-1). On this laptop it uses Windows 11's Energy Meter Interface, with no added kernel driver. The reading is Intel RAPL **CPU-package power, including iGPU**, not external wall power and not GPU-only power.

Close build jobs and other heavy workloads before timing. CPU and hybrid runs use eight timed repetitions; all-model DirectML uses three. The example below measures hybrid; replace the two names to run CPU or full DirectML.

```powershell
.venv\Scripts\python.exe -m ocria_igpu.pipeline_bench --device hybrid `
  --ort-dylib .venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll `
  --powerjoular tools\PowerJoular\powerjoular.exe --idle-seconds 5 `
  --case-limit 8 --repeats 8 --output results\perf-hybrid.json
```

Cold first-page setup is excluded from steady-state latency. Reports contain per-page timings, deterministic output hashes, peak working set, process CPU time, per-process GPU counters and package-energy summaries. `reports/latest.json` also records idle-subtracted energy, but this is less reliable when idle power varies between runs.

Regenerate the consolidated report and run checks:

```powershell
.venv\Scripts\python.exe -m ocria_igpu.report
.venv\Scripts\python.exe -m pytest -q
$env:OCRIA_IGPU_TEST_NATIVE = "1"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests
```

Native tests spawn fresh Python processes for CPU and hybrid, so the process-cached provider state cannot let one backend masquerade as another. The Rust configuration test can be run with:

```bat
cargo test --release -p liteparse --no-default-features --features ocria-directml config::tests::test_default_config -- --exact
```

Run that command inside `native\liteparse` with the Rust and MSVC environment loaded.

## What changed

- `native/liteparse/crates/liteparse/src/ocr/ocria/pool.rs`: chooses DirectML per model (`cpu`, `hybrid`, or `directml`) with CPU appended for supported fallback operations.
- Native Cargo feature `ocria-directml`, forwarded by the Python binding.
- Native default OCR enablement recognises OCRia-nano as a built-in engine even in the no-Tesseract build.
- `src/ocria_igpu`: deterministic dataset preparation, CER/WER and ParseBench scoring, model microbenchmarks, native end-to-end benchmarks, PDH GPU telemetry, optional PowerJoular telemetry, result generation and tests.
- `scripts/build-directml.cmd`: replaces the actual packaged native extension using the checked Python build path.

An OpenVINO detector microbenchmark was also tested, but it is not integrated into the native pipeline. DirectML was selected for the deliverable because it has lower cold startup and preserves throughput and accuracy across the full workflow.

## Licensing and artefacts

LiteParse remains Apache-2.0 and ONNX Runtime remains MIT. **The OCRia-nano-1 weights and bundled model metadata have a separate restricted OCRia-nano-1 Model License**, not the Apache or MIT licence. The model is not represented as open-source software. Review [the model card and licence](https://huggingface.co/llamaindex/OCRia-nano-1) before using or redistributing them. Attachment A restricts certain commercial uses, including uses above its US$2 million revenue/funding thresholds and provision of a competing service; research, personal and other permitted uses are governed by the same full text.

Model files are downloaded to `%LOCALAPPDATA%\liteparse\models\ocria-nano`, not committed here. Dataset downloads and raw benchmark outputs are excluded by `.gitignore` and remain on the local machine. Temporary package caches and generated native build artefacts also stay local. The installed model's `LICENSE` file is the authoritative local copy.

## Sources

- [OCRia-nano-1 model card](https://huggingface.co/llamaindex/OCRia-nano-1)
- [Official announcement and technical-report link](https://www.llamaindex.ai/blog/introducing-ocria-nano-1)
- [LiteParse](https://github.com/run-llama/liteparse)
- [ParseBench-2](https://huggingface.co/datasets/llamaindex/ParseBench-2)
- [ONNX Runtime DirectML provider](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
- [PowerJoular platform and sensor scope](https://joular.github.io/powerjoular/guide/supported_platforms.html)
