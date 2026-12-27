"""Score a very large CSV with flat memory use.

python batch.py history.csv customers.csv results.csv --target Churn --positive Yes
"""
import argparse
from pathlib import Path

import pandas as pd

from churn import engine

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("history", help="past customers, with the churn column")
parser.add_argument("customers", help="CSV of customers to score (comma separated, UTF-8)")
parser.add_argument("output")
parser.add_argument("--target", required=True)
parser.add_argument("--positive", required=True, help="value that means the customer left")
parser.add_argument("--exclude", nargs="*", default=[], help="extra columns to ignore")
parser.add_argument("--chunk", type=int, default=100_000)
args = parser.parse_args()

if Path(args.output).resolve() in (Path(args.history).resolve(), Path(args.customers).resolve()):
    raise SystemExit("Output must be a different file from the inputs.")
history = engine.load_table(Path(args.history).read_bytes(), args.history)
matches = [v for v in history[args.target].dropna().unique() if str(v).lower() == args.positive.lower()]
if not matches:
    raise SystemExit(f"'{args.positive}' is not a value in column '{args.target}'.")
history[args.target] = history[args.target].eq(matches[0]).map({True: "Yes", False: "No"}).where(
    history[args.target].notna())
labels = engine.make_labels(history[args.target], "Yes")
skip = set(engine.suggest_exclusions(history, args.target, labels)) | set(args.exclude)
print("Columns not used:", ", ".join(sorted(skip)) or "none")
model = engine.train(history, args.target, "Yes", list(skip))
del history
t = model["threshold"]
print(f"Model: {model['best_model']}, test ROC AUC {model['metrics']['ROC AUC']:.3f}")

total = 0
# results from each chunk are sorted by risk; the file as a whole keeps chunk order
for chunk in pd.read_csv(args.customers, chunksize=args.chunk):
    chunk = engine.clean_frame(chunk)
    result = engine.score(model, chunk, t / 2, t)
    data = engine.to_safe_csv(result)
    if total:
        data = data.split(b"\n", 1)[1]  # drop the repeated header
    with open(args.output, "ab" if total else "wb") as handle:
        handle.write(data)
    total += len(result)
    print(f"Scored {total:,} rows")
