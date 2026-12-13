"""Evaluate the private grouping pipeline against independent, frozen labels."""
import hashlib
import json
import os
import time
from collections import Counter
from email.message import EmailMessage
from itertools import combinations
from pathlib import Path

if __package__:
    from . import retrieval as ir
else:
    import retrieval as ir

BASE = Path(__file__).resolve().parent / "inbox/gmail-120"


def score(ref, pred):
    assert set(ref) == set(pred) and len(ref) >= 2
    counts = Counter((ref[a] == ref[b], pred[a] == pred[b])
                     for a,b in combinations(ref, 2))
    tp, fp, fn = counts[True, True], counts[False, True], counts[True, False]
    def ratio(a,b):
        return a/b if b else None
    r, p = Counter(ref.values()), Counter(pred.values())
    cross = Counter((ref[k], pred[k]) for k in ref)
    bp = sum(n*n/p[j] for (i,j),n in cross.items())/len(ref)
    br = sum(n*n/r[i] for (i,j),n in cross.items())/len(ref)
    exact = [n for (i,j),n in cross.items() if n == r[i] == p[j]]
    return dict(n=len(ref), pairs=counts.total(), tp=tp, fp=fp, fn=fn, tn=counts[False,False],
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn),
                bcubed_precision=bp, bcubed_recall=br, bcubed_f1=2*bp*br/(bp+br),
                reference_groups=len(r), predicted_groups=len(p),
                exact_groups=len(exact), exact_members=sum(exact),
                reference_singletons=list(r.values()).count(1),
                predicted_singletons=list(p.values()).count(1),
                largest_reference=max(r.values()), largest_prediction=max(p.values()))


def predict(data, search="legacy"):
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    assert ir.ex.OLLAMA_URL == "http://localhost:11434/api/chat"
    assert ir.ex.OLLAMA_MODEL == "qwen3:8b"
    start = time.perf_counter()
    raw = []
    for row in data:
        assert set(row)=={"id","subject","body"}
        msg = EmailMessage()
        msg["Subject"] = " ".join(row["subject"].splitlines())
        msg.set_content(row["body"])
        raw.append(msg.as_bytes())
    parsed = ir.parse_mime_messages(raw)
    assert len(parsed) == len(data)
    if __package__:
        from .entity_index import EntityIndex
    else:
        from entity_index import EntityIndex
    index = EntityIndex(parsed, approximate=search=="ann") if search != "legacy" else None
    candidates = index.candidates() if index else ir.retrieve_candidates(parsed)
    metrics = ir._CallMetrics()
    clusters, stats = ir._run_stage3_clustering(
        parsed, candidates, ir._CheckpointStore(None, "private",len(raw)), metrics, verbose=True,
        entity_index=index)
    assert sorted(i for g in clusters for i in g.email_indices) == list(range(len(data)))
    pred = {data[i]["id"]: g.group_id for g in clusters for i in g.email_indices}
    links = {tuple(sorted((data[c.email_idx]["id"], data[x.target_idx]["id"])))
             for c in candidates for x in c.candidates}
    return pred,links,dict(seconds=round(time.perf_counter()-start,2), calls=metrics.stage3_calls,
                           errors=metrics.transport_or_schema_errors, model=ir.ex.OLLAMA_MODEL,
                           isolated_units=stats["isolated_units_skipping_rerank"])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", choices=["legacy","ann","exact"], default="ann")
    search = parser.parse_args().search
    files = [BASE / name for name in ("messages.json","neon-reference.json")]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(
            "Private evaluation dataset not found in inbox/gmail-120/ "
            f"(missing: {', '.join(missing)}). This optional folder is excluded from git/submissions."
        )
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    data, labels = [json.loads(p.read_bytes()) for p in files]
    ref = {q["id"]:q["group"] for q in labels}
    assert len(labels)==len(data)==len(ref)==120 and set(ref)=={x["id"] for x in data}
    assert all(isinstance(v,str) and v.strip() for v in ref.values())
    conf = {q["id"]:q["confidence"].lower() for q in labels}
    assert set(conf.values()) <= {"high","medium","low"}
    pred, links, perf = predict(data, search)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name] for p in files)
    base = score(ref,pred)
    report = dict(search=search,hashes=hashes, runtime=perf, overall=base, confidence=dict(Counter(conf.values())),
                  candidates=len(links), candidate_hits=sum(ref[a]==ref[b] for a,b in links))
    high = {k:v for k,v in ref.items() if conf[k]=="high"}
    if len(high)>1:
        report["high"] = score(high,{k:pred[k] for k in high})
    rows = [dict(id=k,neon_group=ref[k],confidence=conf[k],qwen_group=pred[k]) for k in ref]
    for name, value in [("comparison",rows),("metrics",report)]:
        (BASE/(name+"-entity-"+search+".json")).write_text(json.dumps(value,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
