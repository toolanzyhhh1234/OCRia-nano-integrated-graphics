import argparse
import json
import os
import re
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import jiwer

IMAGE = re.compile(r"!\[[^]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^]]+)]\([^)]*\)")
HTML_IMAGE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
BLOCKQUOTE = re.compile(r"^\s*>\s?", re.MULTILINE)
LIST_MARKER = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+", re.MULTILINE)


def plain_text(markdown: str) -> str:
    text = IMAGE.sub("", markdown)
    text = HTML_IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = HEADING.sub("", text)
    text = BLOCKQUOTE.sub("", text)
    text = LIST_MARKER.sub("", text)
    text = re.sub(r"(?<!\\)[*_`~#|]", "", text)
    return text.replace("\\", "")


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def edit_totals(measures) -> dict[str, int]:
    return {
        "hits": int(measures.hits),
        "substitutions": int(measures.substitutions),
        "deletions": int(measures.deletions),
        "insertions": int(measures.insertions),
    }


def rate(totals: dict[str, int]) -> float:
    reference = totals["hits"] + totals["substitutions"] + totals["deletions"]
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    return errors / reference if reference else float(bool(errors))


def add_totals(target: dict[str, int], source: dict[str, int]) -> None:
    for key in target:
        target[key] += source[key]


def score_case(expected: str, actual: str) -> dict:
    reference = normalise(plain_text(expected))
    hypothesis = normalise(actual)
    character = jiwer.process_characters(reference, hypothesis)
    words = jiwer.process_words(reference, hypothesis)
    return {
        "cer": character.cer,
        "wer": words.wer,
        "character_totals": edit_totals(character),
        "word_totals": edit_totals(words),
        "reference_characters": len(reference),
        "hypothesis_characters": len(hypothesis),
    }


def mean_present(cases: list[dict], metric: str) -> float | None:
    values = [case["metrics"][metric] for case in cases if case["metrics"][metric] is not None]
    return statistics.fmean(values) if values else None


def aggregate(cases: list[dict]) -> dict:
    character = {"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 0}
    words = character.copy()
    categories = defaultdict(list)
    for case in cases:
        add_totals(character, case["metrics"]["character_totals"])
        add_totals(words, case["metrics"]["word_totals"])
        categories[case["category"]].append(case)
    return {
        "pages": len(cases),
        "text_next_score": mean_present(cases, "text_next_score"),
        "text_recall": mean_present(cases, "text_recall"),
        "micro_cer": rate(character),
        "micro_wer": rate(words),
        "macro_page_cer": statistics.fmean(case["metrics"]["cer"] for case in cases),
        "median_page_cer": statistics.median(case["metrics"]["cer"] for case in cases),
        "mean_latency_seconds": statistics.fmean(case["latency_seconds"] for case in cases),
        "by_category": {
            name: {
                "pages": len(items),
                "text_next_score": mean_present(items, "text_next_score"),
                "text_recall": mean_present(items, "text_recall"),
                "micro_cer": rate(
                    {
                        key: sum(case["metrics"]["character_totals"][key] for case in items)
                        for key in character
                    }
                ),
                "micro_wer": rate(
                    {
                        key: sum(case["metrics"]["word_totals"][key] for case in items)
                        for key in words
                    }
                ),
            }
            for name, items in sorted(categories.items())
        },
    }


def evaluate(
    manifest_path: Path,
    output: Path,
    device: str = "cpu",
    ort_dylib: Path | None = None,
) -> dict:
    if ort_dylib:
        os.environ["ORT_DYLIB_PATH"] = str(ort_dylib.resolve())
    os.environ["OCRIA_ORT_DEVICE"] = device
    import liteparse._liteparse as native
    from liteparse import LiteParse
    from parse_bench.evaluation.metrics.parse.text_next import score_text_next

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parser = LiteParse(
        ocr_backend="ocria-nano",
        ocr_enabled=True,
        ocr_failure_fatal=True,
        output_format="markdown",
        image_mode="off",
        num_workers=1,
    )
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    nonempty_pages = 0
    for number, case in enumerate(manifest["cases"], start=1):
        image = manifest_path.parent.parent.parent / case["image"]
        started = time.perf_counter()
        result = parser.parse(str(image))
        latency = time.perf_counter() - started
        if result.text.strip():
            nonempty_pages += 1
        (output / f"{case['id'].replace('/', '__')}.md").write_text(result.text, encoding="utf-8")
        scored = score_case(case["expected_markdown"], result.text)
        official = score_text_next(case["expected_markdown"], result.text)
        scored.update(
            {
                "text_next_score": official.score * 100,
                "text_recall": official.recall,
                "text_order": official.order,
            }
        )
        cases.append({**case, "metrics": scored, "latency_seconds": latency})
        print(
            f"[{number}/{len(manifest['cases'])}] {case['id']}: "
            f"CER={scored['cer']:.3f}, text={official.score * 100:.1f}, "
            f"recall={official.recall:.3f}, {latency:.2f}s",
            flush=True,
        )
    if nonempty_pages == 0:
        raise RuntimeError("OCR returned no text on any evaluated page")
    report = {
        "model": "OCRia-nano-1@1.0.0",
        "pipeline": "LiteParse 2.21.4",
        "scorer": "parse-bench 2.2.4 text_next",
        "execution_mode": device,
        "native_extension": native.__file__,
        "onnxruntime_library": str(ort_dylib) if ort_dylib else "bundled",
        "dataset_commit": manifest["dataset_commit"],
        "summary": aggregate(cases),
        "printed_only": aggregate(
            [case for case in cases if case["category"] != "text_handwritting"]
        ),
        "cases": cases,
    }
    report_path = output / "quality.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/quality-v1/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("results/cpu-quality"))
    parser.add_argument("--device", choices=["cpu", "hybrid", "directml"], default="cpu")
    parser.add_argument("--ort-dylib", type=Path)
    args = parser.parse_args()
    report = evaluate(args.manifest, args.output, args.device, args.ort_dylib)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
