"""Generate and persist TSRBench charts for all observations."""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from tsrbench import (
    CHARTS_ROOT,
    TASKS,
    chart_path_for_task,
    generate_observation_chart,
    is_valid_chart_file,
    load_task,
    missing_task_files,
    save_chart_jpeg,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate persisted TSRBench JPEG charts for all observations."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate charts even when a valid JPEG already exists.",
    )
    return parser.parse_args()


def charts_disk_usage(charts_root: Path) -> int:
    if not charts_root.exists():
        return 0
    return sum(path.stat().st_size for path in charts_root.rglob("*.jpg") if path.is_file())


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def persist_observation_chart(
    record: dict,
    task: str,
    index: int,
    charts_root: Path,
    force: bool = False,
) -> str:
    """Save one chart, skipping a valid existing JPEG unless force is set."""
    path = chart_path_for_task(task, index, charts_root)
    if not force and is_valid_chart_file(path):
        return "skipped"
    image_jpeg = generate_observation_chart(record, task)
    save_chart_jpeg(path, image_jpeg)
    return "generated"


def generate_all_charts(force: bool = False) -> dict:
    missing = missing_task_files()
    if missing:
        raise FileNotFoundError(
            "TSRBench dataset is incomplete. Missing tasks: " + ", ".join(missing)
        )

    task_records = {item["task"]: load_task(item["task"]) for item in TASKS}
    total = sum(len(records) for records in task_records.values())
    totals = {"generated": 0, "skipped": 0, "failed": 0}
    per_task: dict[str, dict[str, int]] = {}
    failures: list[str] = []

    progress = tqdm(
        total=total,
        unit="obs",
        dynamic_ncols=True,
    )
    try:
        for item in TASKS:
            category = item["category"]
            task = item["task"]
            records = task_records[task]
            counts = {"generated": 0, "skipped": 0, "failed": 0}
            progress.set_description(f"{category}/{task}")
            for index, record in enumerate(records):
                try:
                    status = persist_observation_chart(
                        record, task, index, CHARTS_ROOT, force=force
                    )
                    counts[status] += 1
                    totals[status] += 1
                except Exception as exc:
                    counts["failed"] += 1
                    totals["failed"] += 1
                    message = f"{category}/{task} index {index}: {exc}"
                    failures.append(message)
                    tqdm.write(f"FAILED {message}")
                progress.set_postfix(
                    generated=totals["generated"],
                    skipped=totals["skipped"],
                    failed=totals["failed"],
                    refresh=False,
                )
                progress.update(1)
            per_task[task] = counts
    finally:
        progress.close()

    return {
        "total": total,
        "totals": totals,
        "per_task": per_task,
        "failures": failures,
        "disk_usage": charts_disk_usage(CHARTS_ROOT),
        "charts_root": CHARTS_ROOT,
    }


def print_summary(result: dict) -> None:
    print("\nChart generation summary")
    for item in TASKS:
        counts = result["per_task"][item["task"]]
        print(
            f"{item['category']}/{item['task']}: "
            f"generated={counts['generated']} "
            f"skipped={counts['skipped']} "
            f"failed={counts['failed']}"
        )
    totals = result["totals"]
    print(
        f"Total: observations={result['total']} "
        f"generated={totals['generated']} "
        f"skipped={totals['skipped']} "
        f"failed={totals['failed']}"
    )
    print(f"Disk usage: {format_bytes(result['disk_usage'])} in {result['charts_root']}")
    if result["failures"]:
        print("Failures:")
        for failure in result["failures"]:
            print(f"  {failure}")


def main() -> int:
    args = parse_args()
    try:
        result = generate_all_charts(force=args.force)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print_summary(result)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
