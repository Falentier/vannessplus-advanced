"""Group already-masked email text locally without storing model prompts or responses."""
import json
import os
import re
from collections import Counter
from email.message import EmailMessage
from pathlib import Path

if __package__:
    from . import retrieval as ir
else:
    import retrieval as ir


def main():
    folder = Path(__file__).resolve().parent / "inbox" / "gmail-120"
    msg_file = folder / "messages.json"
    if not msg_file.exists():
        raise SystemExit(
            f"Private dataset not found: {msg_file}. This optional folder is excluded from git/submissions."
        )
    messages = json.loads(msg_file.read_text("utf8"))
    assert len(messages) == len({row["id"] for row in messages}) == 120
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    assert ir.ex.OLLAMA_URL == "http://localhost:11434/api/chat"
    raw = []
    for row in messages:
        assert set(row) == {"id", "subject", "body"}
        assert not re.search(r"@|https?://|\d{5}", row["body"] + row["subject"], re.I)
        m = EmailMessage()
        m["Subject"] = " ".join(row["subject"].splitlines())
        m.set_content(row["body"])
        raw.append(m.as_bytes())
    emails = ir.parse_mime_messages(raw)
    assert len(emails) == len(raw)
    candidates = ir.retrieve_candidates(emails)
    metrics = ir._CallMetrics()
    groups, stats = ir._run_stage3_clustering(
        emails, candidates, ir._CheckpointStore(None, "private", len(raw)), metrics)
    assert sorted(i for group in groups for i in group.email_indices) == list(range(len(raw)))
    assignments = {i:group.group_id for group in groups for i in group.email_indices}
    predictions = [{
        "predicted_group":g.group_id,
        "member_ids":[messages[i]["id"] for i in g.email_indices],
        "representative_subject":messages[g.email_indices[0]]["subject"],
    } for g in groups]
    rows = [dict(row, predicted_group=assignments[i], verified_group=None)
            for i,row in enumerate(messages)]
    for name, data in [("groups", predictions), ("dataset", rows)]:
        output = folder / (name + ".json")
        with output.open("x", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print("Size histogram",dict(Counter(len(g.email_indices) for g in groups)))
    print("Groups",len(groups),"Model calls",metrics.stage3_calls,
          "Errors",metrics.transport_or_schema_errors,
          "Isolated units",stats["isolated_units_skipping_rerank"])


if __name__ == "__main__":
    main()
