"""Independent mixed inbox smoke test. Labels are only used for scoring."""
import argparse
import json
from email.message import EmailMessage
from itertools import combinations
from pathlib import Path

if __package__:
    from .entity_index import EntityIndex
else:
    from entity_index import EntityIndex
if __package__:
    from .retrieval import parse_mime_messages, summarize_detailed
else:
    from retrieval import parse_mime_messages, summarize_detailed


def make_email(sender, subject, body):
    message = EmailMessage()
    message["From"] = sender
    message["Subject"] = subject
    message.set_content(body)
    return message.as_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = json.loads((root/"data/mixed-inbox.json").read_bytes())
    raw = [make_email(*row[1:]) for row in data]
    pairs = list(combinations(range(len(raw)), 2))
    expected = {(i,j) for i,j in pairs if data[i][0] == data[j][0]}
    records = EntityIndex(parse_mime_messages(raw), approximate=True).candidates()
    candidates = {tuple(sorted((entry.email_idx, other.target_idx)))
                  for entry in records for other in entry.candidates}
    print("Candidate hits",len(expected & candidates),"of",len(expected),
          "from",len(candidates),"candidate pairs")
    if not args.live:
        return
    details = summarize_detailed(raw, search="ann", verbose=True)
    groups = {e["email_idx"]: set(e["actual_group_keys"]) for e in details["emails"]}
    actual = {(i,j) for i,j in pairs if groups[i] & groups[j]}
    details["comparison"] = dict(correct_pairs=len(actual & expected),
        expected_pairs=len(expected), extra=sorted(actual-expected),
        missed=sorted(expected-actual), assigned=sum(map(bool,groups.values())))
    (root/"results/mixed-inbox.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf8")
    print(details["comparison"])


if __name__ == "__main__":
    main()
