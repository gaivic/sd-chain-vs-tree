"""Recompute the paper tables from unprofiled trials using only the standard library."""

import csv
import math
from collections import Counter
from pathlib import Path

BASE = Path(__file__).parent


def read(name):
    with (BASE / name).open(newline="") as file:
        return list(csv.DictReader(file))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    trials = read("trials.csv")
    ids = Counter((t["host"], t["run"], t["C"], t["repeat"]) for t in trials)
    check(len(ids) == len(trials) == 327, "Duplicate or missing trials")
    covered = set()
    for host, filename, count in [("A", "grid.csv", 49), ("B", "followup.csv", 19)]:
        table = read(filename)
        check(len(table) == count, filename)
        for row in table:
            labels = ["exp1-" + row["method"]] if host == "A" else row["arm"].split()
            batch = [
                t
                for t in trials
                if t["host"] == host and t["run"] in labels and t["C"] == row["C"]
            ]
            key = (host, labels, row["C"])
            check(len(batch) == int(row.get("repeats", 3)), key)
            for t in batch:
                uid = (host, t["run"], t["C"], t["repeat"])
                check(uid not in covered, uid)
                covered.add(uid)
            y = sum(int(t["Y"]) for t in batch)
            seconds = sum(float(t["T"]) for t in batch)
            rates = [int(t["Y"]) / float(t["T"]) for t in batch]
            metrics = dict(
                Y=y, T=seconds, throughput=y / seconds, min=min(rates), max=max(rates)
            )
            if labels != ["exp1-ar"]:
                events = sum(int(t["E"]) for t in batch)
                metrics.update(E=events, progress=y / events)
                metrics["rate" if host == "A" else "event_rate"] = events / seconds
            else:
                check(all(row[k] == "" for k in ["progress", "E", "rate"]), key)
            for field, value in metrics.items():
                check(
                    math.isclose(float(row[field]), value, rel_tol=1e-9),
                    (key, field, row[field], value),
                )
        print(f"{filename} verified ({count} cells)")
    extras = Counter(uid[1].split("-")[0] for uid in ids.keys() - covered)
    check(extras == {"exp3c": 36, "exp4": 63}, extras)
    print(
        f"{len(covered)} trials used in tables, 36 execution-mode and 63 context trials listed separately."
    )


if __name__ == "__main__":
    main()
