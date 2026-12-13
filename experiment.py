"""Compare prompting variants on dev, then score the locked choice and baseline on test."""
import argparse
import hashlib
import json
import re
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
if __package__:
    from . import extract as ex
else:
    import extract as ex
if __package__:
    from .mail_summary import read_email, topic_key
else:
    from mail_summary import read_email, topic_key

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "prompt-trials.json"


def choose(train, mail, method):
    if method == "zero":
        return []
    if method == "fixed":
        return train[:2]
    def grams(row):
        s = (row["subject"] + " " + row["body"]).casefold()
        return {s[i:i+3] for i in range(len(s)-2)}
    query = grams(mail)
    def similarity(row):
        g = grams(row)
        return len(g & query) / max(1, len(g | query))
    return sorted(train, key=similarity, reverse=True)[:2]


def hybrid(subject, body, prediction):
    # Only reconcile successful schedules. Never override a rejection.
    if "rows" in prediction:
        try:
            rows = ex.extract(subject, body, "rules")
        except ValueError:
            return prediction
        return {"rows": rows}
    return prediction


def score(data, predictions):
    pairs = Counter()
    actual, gold = Counter(), Counter()
    facts = total = 0
    keys = []
    for i, (mail, pred) in enumerate(zip(data, predictions, strict=True)):
        gold.update((i,*row) for row in mail.get("rows", []))
        actual.update((i,*row) for row in pred.get("rows", []))
        if "fact" in mail:
            total += 1
            facts += mail["fact"] in re.findall(r"\d+",pred.get("summary", ""))
        groups = {"role:"+r[1].casefold() for r in pred.get("rows", [])}
        if pred.get("topic"):
            groups.add("topic:"+topic_key(pred["topic"]).casefold())
        keys.append(groups)
    for i,j in combinations(range(len(data)),2):
        pairs[data[i]["group"] == data[j]["group"], bool(keys[i] & keys[j])] += 1
    tp = pairs[True,True]
    pair = 2*tp / max(1, 2*tp+pairs[True,False]+pairs[False,True])
    row = 2*(actual & gold).total()/max(1, actual.total()+gold.total())
    return dict(pair_f1=pair, row_f1=row, facts=facts, total=total,
                review=sum(not key for key in keys), mean=(pair+row+facts/total)/3 if total else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    out.parent.mkdir(exist_ok=True, parents=True)
    files = {s:ROOT/"data"/"prompts"/(s+".json") for s in ("train","dev","test")}
    hashes = {s:hashlib.sha256(p.read_bytes()).hexdigest() for s,p in files.items()}
    report = json.loads(out.read_text("utf8")) if out.exists() else {"sha256":hashes}
    assert hashes == report["sha256"]
    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf8")
        tmp.replace(out)
    def load(s):
        return json.loads(files[s].read_text("utf8"))
    train = load("train")
    seen = set()
    for split in files:
        for mail in load(split):
            key = (mail["subject"],mail["body"])
            assert key not in seen
            seen.add(key)
    for split in ("dev","test"):
        data = load(split)
        methods = ["zero","fixed","dynamic"] if split=="dev" else list(dict.fromkeys(
            ["zero",report["selection"].split("+")[0]]))
        results = report.setdefault(split,{})
        for method in methods:
            trial = results.setdefault(method,{"predictions":[]})
            preds = trial["predictions"]
            for mail in data[len(preds):]:
                examples = choose(train,mail,method)
                start = time.perf_counter()
                try:
                    pred = read_email(mail["subject"],mail["body"],examples=examples)
                except ValueError as err:
                    pred = {"review":str(err)}
                pred.update(seconds=round(time.perf_counter()-start,2),
                            examples=[train.index(x) for x in examples])
                preds.append(pred)
                save()
                print(split,method,len(preds),flush=True)
            trial["metrics"] = score(data,preds)
            if split=="dev" or report.get("selection")==method+"+rules":
                merged = [hybrid(m["subject"],m["body"],p) for m,p in zip(data,preds)]
                results[method+"+rules"] = {"metrics":score(data,merged),"predictions":merged}
            save()
        if split=="dev":
            report["selection"] = max((k for k in results if not k.startswith("zero")),
                                      key=lambda k:results[k]["metrics"]["mean"])
            save()


if __name__=="__main__":
    main()
