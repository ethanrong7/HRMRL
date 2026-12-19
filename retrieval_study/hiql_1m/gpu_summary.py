"""Summarize GPU telemetry in a collected receipt or a campaign directory."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, median


def read_samples(path):
    samples = []
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 6:
                continue
            try:
                stamp = datetime.fromisoformat(row[0].strip().replace("/", "-"))
                stamp = stamp.replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
            metrics = []
            for value in row[1:]:
                try:
                    metrics.append(float(value.strip()))
                except ValueError:
                    metrics.append(None)
            samples.append((stamp, metrics))
    return sorted(samples, key=lambda row: row[0])


def first_update(path, earliest, latest):
    """Find the first completed update in the most recent matching attempt."""
    if not path.is_file():
        return None
    starts, updates = {}, {}
    with path.open() as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event") == "start":
                starts[record["attempt"]] = record["time"]
            elif record.get("event") == "train":
                updates.setdefault(record["attempt"], record["seconds"])
    attempts = [attempt for attempt, start in starts.items() if earliest <= start <= latest]
    if not attempts:
        return None
    attempt = max(attempts, key=starts.get)
    if attempt in updates:
        return starts[attempt] + updates[attempt]
    return None


def summarize(samples):
    if not samples:
        return "no samples"
    gpu, memory, used, total, power = ([row[1][i] for row in samples if row[1][i] is not None]
                                      for i in range(5))

    def fmt(values, statistic):
        return f"{statistic(values):.1f}" if values else "N/A"

    return (f"n={len(samples)} GPU mean/median={fmt(gpu, mean)}/{fmt(gpu, median)}% "
            f"memory activity mean={fmt(memory, mean)}% "
            f"VRAM peak/total={fmt(used, max)}/{fmt(total, max)} MiB "
            f"power mean={fmt(power, mean)} W")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="Directory containing logs/ and runs/")
    parser.add_argument("--minutes", type=float, default=5, help="Latest telemetry window")
    args = parser.parse_args()
    if args.minutes <= 0:
        parser.error("--minutes must be positive")
    files = sorted((args.receipt / "logs").glob("gpu-*.csv"))
    if not files:
        print("No GPU telemetry collected yet.")
    for path in files:
        dataset, arm, job = path.stem.removeprefix("gpu-").rsplit("-", 2)
        samples = read_samples(path)
        print(f"{dataset}/{arm} Slurm {job}")
        if not samples:
            print("  No valid samples.")
            continue
        earliest, latest = samples[0][0], samples[-1][0]
        print(f"  Last sample {datetime.fromtimestamp(latest, timezone.utc).isoformat(timespec='seconds')}")
        recent = [row for row in samples if row[0] >= latest - args.minutes * 60]
        print(f"  Latest {args.minutes:g} min: {summarize(recent)}")
        cutoff = first_update(args.receipt / "runs" / dataset / arm / "train.jsonl",
                              earliest - 5, latest + 5)
        sustained = [row for row in samples if cutoff is not None and row[0] >= cutoff]
        print(f"  After first update: {summarize(sustained)}")


if __name__ == "__main__":
    main()
