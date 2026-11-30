"""Patient-wise train / val / test split of CHB-MIT. Writes split.csv (one row per recording)."""
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

DATA = Path("data/chb-mit")
SAME_PERSON = {"chb21": "chb01"}                 # recorded from the same subject
SIZES = {"train": 16, "val": 3, "test": 4}       # number of subjects (23 in total)
SEED, TRIES = 0, 100_000
AGE_BANDS = ((0, 7), (7, 13), (13, 99))          # under 7, 7 to 12, 13 and over
MAX_SHARE = 0.4                                  # most of a val/test split's seizures one subject may hold

excluded = {row["file"] for row in csv.DictReader(open("excluded_recordings.csv"))}


def seizure_times(patient):
    """{recording name: [(start_s, end_s), ...]} from the patient's summary file."""
    text = (DATA / patient / f"{patient}-summary.txt").read_text(errors="replace")
    found = {}
    for block in text.split("File Name:")[1:]:
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)
        found[block.split()[0]] = [(int(a), int(b)) for a, b in zip(starts, ends)]
    return found


def subject_ages():
    """{case: age in years} from SUBJECT-INFO (chb24 is not listed there)."""
    found = {}
    for line in (DATA / "SUBJECT-INFO").read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].startswith("chb"):
            found[parts[0]] = float(parts[2])
    return found


def hours(path):
    with open(path, "rb") as f:
        header = f.read(256)
    return int(header[236:244]) * float(header[244:252]) / 3600


rows, times = [], {}
for path in sorted(DATA.glob("chb*/*.edf")):
    name, patient = path.name, path.parent.name
    if f"{patient}/{name}" in excluded:
        continue
    times.setdefault(patient, seizure_times(patient))
    found = times[patient].get(name, [])         # unlisted recordings have no seizures
    rows.append({"file": f"{patient}/{name}", "patient": patient,
                 "subject": SAME_PERSON.get(patient, patient), "hours": round(hours(path), 4),
                 "seizures": len(found), "seizure_seconds": sum(b - a for a, b in found)})

METRICS = ("hours", "seizures", "seizure_seconds")
per_subject = defaultdict(lambda: dict.fromkeys(METRICS, 0))
for row in rows:
    for m in METRICS:
        per_subject[row["subject"]][m] += row[m]
subjects = sorted(per_subject)
assert len(subjects) == sum(SIZES.values()), f"expected {sum(SIZES.values())} subjects, found {len(subjects)}"
total = {m: sum(per_subject[s][m] for s in subjects) for m in METRICS}


def assign(order):
    it = iter(order)
    return {split: [next(it) for _ in range(n)] for split, n in SIZES.items()}


AGE = subject_ages()
mean_age = sum(AGE[s] for s in subjects if s in AGE) / sum(s in AGE for s in subjects)


def has_all_ages(members):
    return all(any(lo <= AGE[s] < hi for s in members if s in AGE) for lo, hi in AGE_BANDS)


def split_mean_age(members):
    known = [AGE[s] for s in members if s in AGE]
    return sum(known) / len(known)


def one_subject_dominates(members):
    counts = [per_subject[s]["seizures"] for s in members]
    return max(counts) > MAX_SHARE * sum(counts)


def imbalance(groups):
    """Distance from proportional hours and seizures, plus distance from the overall mean age.
    Splits missing an age band, and val/test sets dominated by one subject, are ruled out."""
    if any(one_subject_dominates(groups[split]) for split in ("val", "test")):
        return float("inf")
    if not all(has_all_ages(members) for members in groups.values()):
        return float("inf")
    data = sum(abs(sum(per_subject[s][m] for s in members) / total[m] - SIZES[split] / len(subjects))
               for split, members in groups.items() for m in METRICS)
    age = sum(abs(split_mean_age(members) - mean_age) / mean_age for members in groups.values())
    return data + age


rng = random.Random(SEED)
best = min((assign(rng.sample(subjects, len(subjects))) for _ in range(TRIES)), key=imbalance)
split_of = {s: split for split, members in best.items() for s in members}

with open("split.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, ["file", "patient", "subject", "split", "hours", "seizures", "seizure_seconds"])
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "split": split_of[row["subject"]]})

print(f"{'split':6} {'subjects':>8} {'files':>6} {'hours':>7} {'seizures':>9} {'seizure s':>10}  patients")
for split in SIZES:
    part = [r for r in rows if split_of[r["subject"]] == split]
    sums = {m: sum(r[m] for r in part) for m in METRICS}
    print(f"{split:6} {len(best[split]):8} {len(part):6} {sums['hours']:7.1f} {sums['seizures']:9} "
          f"{sums['seizure_seconds']:10}  {' '.join(sorted({r['patient'] for r in part}))}")
print(f"{'total':6} {len(subjects):8} {len(rows):6} {total['hours']:7.1f} {total['seizures']:9} {total['seizure_seconds']:10}")
for split, members in best.items():
    ages = ", ".join(f"{s} {AGE[s]:g}" if s in AGE else f"{s} ?" for s in sorted(members))
    print(f"{split} mean age {split_mean_age(members):.1f} (all subjects {mean_age:.1f}): {ages}")
