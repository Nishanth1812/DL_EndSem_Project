"""Demo shot selection: the official-split test shots that exist on disk (the 60-shot Kaggle selection has none locally)."""
import csv, json, os, sys
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
have = {f[:-5] for f in os.listdir(os.path.join(root, "data")) if f.endswith(".zarr")}
test = [int(r["shot_id"]) for r in csv.DictReader(open(os.path.join(root, "data", "shots_random.csv")))
        if r["test"] == "True" and r["shot_id"] in have]
sel = json.load(open(os.path.join(root, "runs", "lstm_fa_robust", "out", "random", "selection.json")))
sel["shots"]["test"] = test
out = os.path.join(root, "demo", "data", "demo_selection.json")
json.dump(sel, open(out, "w"))
print(len(test), "test shots ->", out)
