"""Reconcile saved all-mail predictions with table rules without rerunning Qwen."""
import hashlib
import json
from pathlib import Path

if __package__:
    from .experiment import hybrid, score
else:
    from experiment import hybrid, score


def main():
    root = Path(__file__).resolve().parent
    data = (root / "data/inbox-benchmark.json").read_bytes()
    frozen = json.loads((root / "results/inbox-predictions.json").read_bytes())
    assert frozen["dataset_sha256"] == hashlib.sha256(data).hexdigest()
    assert frozen["completed"] == frozen["total"]
    labels, original, merged, changed = [], [], [], []
    for mail, pred in zip(json.loads(data), frozen["predictions"], strict=True):
        assert mail["id"] == pred["id"]
        labels.append({"group":mail["gold_group"] or mail["id"], "rows":mail["expected_rows"]})
        result = {}
        if pred["actual_rows"]:
            result = {"rows":pred["actual_rows"]}
        elif pred["raw_topic"]:
            result = {"topic":pred["raw_topic"]}
        alt = hybrid(mail["subject"],mail["body"],result)
        if json.dumps(result, sort_keys=True) != json.dumps(alt, sort_keys=True):
            changed.append({"id":mail["id"],"before":result,"after":alt})
        original.append(result)
        merged.append(alt)
    metrics = {"dataset_sha256":frozen["dataset_sha256"],"changes":changed}
    for name, records in [("original",original),("hybrid",merged)]:
        values = score(labels,records)
        metrics[name] = {key:values[key] for key in ("pair_f1","row_f1","review")}
    (root/"results/hybrid-replay.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8")
    print(metrics["original"],metrics["hybrid"],len(changed))


if __name__ == "__main__":
    main()
