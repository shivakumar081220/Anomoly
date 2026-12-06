"""Download explicitly selected individual Kaggle files to an external cache."""

import argparse
import json

from training.dataset_access import (
    DATASETS,
    cleanup_selected_files,
    download_selected_file,
    load_inventory,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Retrieve one explicitly selected file or clean cached files."
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--file", help="Exact relative file path from the saved inventory.")
    parser.add_argument("--cache-dir", help="External cache; defaults to ANOMOLOY_DATA_CACHE.")
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Delete only selected files recorded in the external cache manifest.",
    )
    args = parser.parse_args(argv)

    if args.clean_cache:
        if args.dataset or args.file:
            parser.error("--clean-cache cannot be combined with --dataset or --file")
        removed = cleanup_selected_files(args.cache_dir)
        print(json.dumps({"removed_files": removed}, indent=2))
        return
    if not args.dataset or not args.file:
        parser.error("--dataset and --file are both required; whole-dataset download is disabled")

    inventory = load_inventory(args.dataset, args.cache_dir)
    result = download_selected_file(
        args.dataset,
        args.file,
        inventory=inventory,
        cache_root=args.cache_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
