import argparse
from pathlib import Path

from ocria_igpu import data, quality


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocria-igpu")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-data", help="Download the pinned quality sample")
    prepare.add_argument("--output", type=Path, default=Path("data/quality-v1"))
    prepare.add_argument("--per-category", type=int, default=4)
    prepare.add_argument("--seed", type=int, default=20261128)
    evaluate = subparsers.add_parser("evaluate", help="Measure CPU OCR quality")
    evaluate.add_argument("--manifest", type=Path, default=Path("data/quality-v1/manifest.json"))
    evaluate.add_argument("--output", type=Path, default=Path("results/cpu-quality"))
    args = parser.parse_args()
    if args.command == "prepare-data":
        data.prepare(args.output, args.per_category, args.seed)
    elif args.command == "evaluate":
        report = quality.evaluate(args.manifest, args.output)
        print(report["summary"])


if __name__ == "__main__":
    main()
