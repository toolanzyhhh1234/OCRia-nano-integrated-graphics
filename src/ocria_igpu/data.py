import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "llamaindex/ParseBench-2"
REVISION = "v2.07"
COMMIT = "7db3b2727d237b3b08f7fdfc80380a45c6d9e3f7"


def category(case_id: str) -> str:
    return case_id.split("__", maxsplit=1)[0].split("/", maxsplit=1)[-1]


def select_cases(rows: list[dict], per_category: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[category(row["id"])].append(row)
    selected = []
    rng = random.Random(seed)
    for name in sorted(groups):
        cases = sorted(groups[name], key=lambda row: row["id"])
        rng.shuffle(cases)
        selected.extend(cases[:per_category])
    return sorted(selected, key=lambda row: row["id"])


def prepare(output: Path, per_category: int, seed: int) -> Path:
    root = output.resolve()
    project = Path.cwd().resolve()
    cache = root / "source"
    index = hf_hub_download(
        DATASET,
        "text.jsonl",
        repo_type="dataset",
        revision=COMMIT,
        local_dir=cache,
    )
    with Path(index).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    cases = select_cases(rows, per_category, seed)
    lit = Path(sys.executable).with_name("lit.exe" if sys.platform == "win32" else "lit")
    if not lit.exists():
        raise RuntimeError("The LiteParse CLI is not installed in this Python environment")

    manifest_cases = []
    for number, row in enumerate(cases, start=1):
        safe_id = row["id"].replace("/", "__")
        document = Path(
            hf_hub_download(
                DATASET,
                row["document"],
                repo_type="dataset",
                revision=COMMIT,
                local_dir=cache,
            )
        )
        image_dir = root / "images" / safe_id
        if not list(image_dir.glob("*.png")):
            subprocess.run(
                [
                    str(lit),
                    "screenshot",
                    str(document),
                    "--output-dir",
                    str(image_dir),
                    "--dpi",
                    "250",
                    "--quiet",
                ],
                check=True,
            )
        images = sorted(image_dir.glob("*.png"))
        if len(images) != 1:
            raise RuntimeError(f"Expected one page for {row['id']}, found {len(images)}")
        entry = {
            "id": row["id"],
            "category": category(row["id"]),
            "source_document": str(document.relative_to(project)),
            "image": str(images[0].relative_to(project)),
            "expected_markdown": row["expected_markdown"],
            "tags": row["tags"],
        }
        manifest_cases.append(entry)
        print(f"[{number}/{len(cases)}] {row['id']}", flush=True)

    manifest = {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "dataset_commit": COMMIT,
        "selection": {"method": "seeded_stratified", "per_category": per_category, "seed": seed},
        "render_dpi": 250,
        "cases": manifest_cases,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/quality-v1"))
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    path = prepare(args.output, args.per_category, args.seed)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
