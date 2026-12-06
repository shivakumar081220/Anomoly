"""Inspect Kaggle metadata and paginated file listings without downloading data."""

import argparse
import json

from training.dataset_access import (
    DATASETS,
    format_inventory_summary,
    inspect_dataset,
    save_inventory,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect Kaggle dataset metadata and file listings only."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASETS),
        default=sorted(DATASETS),
        help="Dataset identifiers to inspect; no files are downloaded.",
    )
    parser.add_argument(
        "--cache-dir",
        help="External metadata/cache directory; defaults to ANOMOLOY_DATA_CACHE.",
    )
    parser.add_argument("--page-size", type=int, default=200)
    args = parser.parse_args(argv)

    summaries = []
    for dataset_id in args.datasets:
        inventory = inspect_dataset(dataset_id, page_size=args.page_size)
        inventory_path = save_inventory(inventory, args.cache_dir)
        summary = format_inventory_summary(inventory)
        summary["inventory_path"] = str(inventory_path)
        summaries.append(summary)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
