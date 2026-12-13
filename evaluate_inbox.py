"""Live benchmark harness for the all-mail AI pipeline (assistant.ingest + assistant.digests + advanced.mail_summary.grouped).

Uses local Ollama qwen3:8b only. Never connects to IMAP, LINE, or any external model.
Does not mock or modify model behavior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import requests

if __package__:
    from . import assistant
else:
    import assistant
if __package__:
    from . import extract as ex
else:
    import extract as ex
if __package__:
    from . import mail_summary
else:
    import mail_summary

BANGKOK = ZoneInfo("Asia/Bangkok")
THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")

FACT_RETENTION_LIMITATIONS = [
    "Lexical substring matching over frozen alias sets cannot credit semantically valid paraphrases or cross-language translations absent from the pre-frozen alias list.",
    "Substring presence checks recall of key tokens, not factual faithfulness, attribution accuracy, or absence of extra hallucinated claims.",
    "Because advanced.mail_summary.PROMPT requests one concise sentence per email, multi-fact emails face an inherent brevity-vs-completeness trade-off.",
    "Fact aliases are frozen prior to evaluation and never tuned to observed model outputs.",
]


def norm_text(text: str) -> str:
    return ex._norm_ws(text).translate(ex.THAI_DIGITS).casefold()


def build_mime_bytes(record: dict) -> bytes:
    msg = EmailMessage()
    msg["From"] = record["from"]
    msg["To"] = record["to"]
    msg["Date"] = record["date"]
    msg["Subject"] = record["subject"]
    msg["Message-ID"] = f"<{record['id']}@benchmark.example.test>"
    ctype = record.get("content_type", "plain")
    if ctype == "plain":
        msg.set_content(record["body"], subtype="plain", charset="utf-8")
    elif ctype == "html":
        msg.set_content(record["body"], subtype="html", charset="utf-8")
    elif ctype == "multipart":
        msg.set_content(record["body"], subtype="plain", charset="utf-8")
        msg.add_alternative(record["html_body"], subtype="html", charset="utf-8")
    else:
        raise ValueError(f"Unsupported content_type {ctype!r} in {record['id']}")
    return msg.as_bytes()


def load_dataset(path: Path) -> tuple[list[dict], str]:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(data, list) or len(data) < 110:
        raise ValueError(f"Expected >=110 benchmark emails, got {len(data) if isinstance(data, list) else type(data)}")
    seen_ids = set()
    seen_sb = set()
    for rec in data:
        rid = rec["id"].strip()
        sb = (rec["subject"].strip(), rec["body"].strip())
        if not rid or not sb[0] or not sb[1] or rid in seen_ids or sb in seen_sb:
            raise ValueError(f"Duplicate or empty email: {rid}")
        seen_ids.add(rid)
        seen_sb.add(sb)
        for name, role, iso in rec.get("expected_rows", []):
            dt = datetime.fromisoformat(iso)
            if not name.strip() or not role.strip() or dt.utcoffset() != timedelta(hours=7):
                raise ValueError(f"Invalid expected_rows in {rid}")
    return data, sha256


def compute_pairwise_metrics(items: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    n = len(items)
    for i in range(n):
        gi = items[i]["gold_group"]
        pi = set(items[i]["actual_group_keys"])
        for j in range(i + 1, n):
            gj = items[j]["gold_group"]
            pj = set(items[j]["actual_group_keys"])
            gold_same = gi is not None and gi == gj
            pred_same = bool(pi & pj)  # Strictly False when either email is rejected
            if gold_same and pred_same:
                tp += 1
            elif (not gold_same) and pred_same:
                fp += 1
            elif gold_same and (not pred_same):
                fn += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None

    groupable = [it for it in items if it["gold_group"] is not None]
    assigned = [it for it in groupable if it["actual_group_keys"]]
    coverage = len(assigned) / len(groupable) if groupable else None

    # B-Cubed P/R/F1 on groupable emails (rejected emails score 0.0 precision and 0.0 recall)
    gold_clusters: dict[str, set[str]] = defaultdict(set)
    pred_clusters: dict[str, set[str]] = defaultdict(set)
    for it in items:
        if it["gold_group"] is not None:
            gold_clusters[it["gold_group"]].add(it["id"])
        for gk in it["actual_group_keys"]:
            pred_clusters[gk].add(it["id"])

    bc_p_vals: list[float] = []
    bc_r_vals: list[float] = []
    for it in groupable:
        g_members = gold_clusters[it["gold_group"]]
        if not it["actual_group_keys"]:
            bc_p_vals.append(0.0)
            bc_r_vals.append(0.0)
            continue
        p_members: set[str] = set()
        for gk in it["actual_group_keys"]:
            p_members |= pred_clusters[gk]
        overlap = len(g_members & p_members)
        bc_p_vals.append(overlap / len(p_members) if p_members else 0.0)
        bc_r_vals.append(overlap / len(g_members) if g_members else 0.0)

    bc_p = sum(bc_p_vals) / len(bc_p_vals) if bc_p_vals else None
    bc_r = sum(bc_r_vals) / len(bc_r_vals) if bc_r_vals else None
    bc_f1 = (2 * bc_p * bc_r / (bc_p + bc_r)) if (bc_p is not None and bc_r is not None and (bc_p + bc_r) > 0) else 0.0

    return {
        "emails": n,
        "groupable_emails": len(groupable),
        "assigned_groupable_emails": len(assigned),
        "coverage": coverage,
        "pairs_total": n * (n - 1) // 2,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
        "bcubed_precision": bc_p,
        "bcubed_recall": bc_r,
        "bcubed_f1": bc_f1,
    }


def parse_digest_schedules(digest_outputs: list[tuple[str | None, str]]) -> set[tuple[str, str, str]]:
    """Parse real assistant.digests schedule outputs into (name, role_casefold, iso_bkk) tuples."""
    parsed: set[tuple[str, str, str]] = set()
    for title, body in digest_outputs:
        if title is None:
            continue
        lines = body.splitlines()
        for line in lines[1:]:
            if "  " not in line:
                continue
            dt_str, name = line.split("  ", 1)
            dt = datetime.strptime(dt_str.strip(), "%d %b %Y %H:%M").replace(tzinfo=BANGKOK)
            parsed.add((name.strip(), title.casefold(), dt.isoformat()))
    return parsed


def compute_latency_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "count": len(values),
        "total_seconds": round(sum(values), 3),
        "median_seconds": round(statistics.median(values), 3),
        "mean_seconds": round(statistics.mean(values), 3),
        "p95_seconds": round(ordered[p95_idx], 3),
        "min_seconds": round(ordered[0], 3),
        "max_seconds": round(ordered[-1], 3),
    }


def evaluate_results(
    dataset: list[dict],
    dataset_sha256: str,
    predictions: list[dict],
    digest_outputs: list[tuple[str | None, str]],
    unresolved_keys: set[str],
    total_wall_seconds: float,
) -> dict:
    # Build digest lookup maps from real assistant.digests(db, None) output
    digest_general_by_key: dict[str, str] = {}
    digest_schedule_keys: set[str] = set()
    digest_serialized: list[dict] = []
    for title, body in digest_outputs:
        if title is None:
            first_line = body.splitlines()[0] if body else ""
            gkey = f"topic:{first_line.casefold()}"
            digest_general_by_key[gkey] = body
            digest_serialized.append({"kind": "general", "group_key": gkey, "title": first_line, "body": body})
        else:
            gkey = f"schedule:{title.casefold()}"
            digest_schedule_keys.add(gkey)
            digest_serialized.append({"kind": "schedule", "group_key": gkey, "title": title, "body": body})

    # Verify tracked actual grouping keys exactly match real assistant.digests output keys
    tracked_keys = {k for p in predictions for k in p["actual_group_keys"]}
    digest_keys = set(digest_general_by_key.keys()) | digest_schedule_keys
    if tracked_keys != digest_keys:
        raise RuntimeError(f"Grouping key mismatch between tracked records and digests(): {tracked_keys ^ digest_keys}")

    # 1. Grouping metrics (overall, general-only, interview-only)
    grouping = {
        "overall": compute_pairwise_metrics(predictions),
        "general_only": compute_pairwise_metrics([p for p in predictions if p["gold_kind"] == "general"]),
        "interview_only": compute_pairwise_metrics([p for p in predictions if p["gold_kind"] == "interview"]),
    }

    # Confusable pairs leakage check
    confusable_pairs = [
        ("gen:project_aurora", "gen:project_aurora_billing"),
        ("gen:project_helios", "gen:project_helios_mobile"),
        ("gen:payroll_api_v2", "gen:payroll_api_v3"),
        ("gen:office_relocation_bkk", "gen:office_relocation_cnx"),
        ("gen:customer_portal_redesign", "gen:partner_portal_redesign"),
        ("sched:ai_engineer", "sched:ai_engineer_intern"),
        ("sched:ai_engineer", "gen:ai_engineer_headcount"),
        ("sched:backend_engineer", "sched:senior_backend_engineer"),
        ("sched:backend_engineer", "gen:backend_onboarding"),
        ("sched:data_engineer", "sched:data_analyst"),
        ("sched:product_manager", "sched:product_designer"),
    ]
    confusable_checks = []
    for g1, g2 in confusable_pairs:
        keys1 = {k for p in predictions if p["gold_group"] == g1 for k in p["actual_group_keys"]}
        keys2 = {k for p in predictions if p["gold_group"] == g2 for k in p["actual_group_keys"]}
        overlap = sorted(keys1 & keys2)
        confusable_checks.append({
            "group_a": g1,
            "group_b": g2,
            "group_a_keys": sorted(keys1),
            "group_b_keys": sorted(keys2),
            "leaked_keys": overlap,
            "separated": len(overlap) == 0,
        })

    # 2. Schedule exact row P/R/F1 (per-email multiset + end-to-end digest)
    total_expected_rows = 0
    total_returned_rows = 0
    total_row_hits = 0
    valid_interview_exact = 0
    valid_interview_total = 0
    fp_rows_from_general = 0
    fp_rows_from_review = 0

    for p in predictions:
        gold_rows = [tuple(r) for r in p["expected_rows"]]
        pred_rows = [tuple(r) for r in p["actual_rows"]]
        missing = list((Counter(gold_rows) - Counter(pred_rows)).elements())
        extra = list((Counter(pred_rows) - Counter(gold_rows)).elements())
        hits = len(gold_rows) - len(missing)
        p["schedule_missing_rows"] = [list(r) for r in missing]
        p["schedule_extra_rows"] = [list(r) for r in extra]
        p["schedule_exact"] = (not missing and not extra)

        total_expected_rows += len(gold_rows)
        total_returned_rows += len(pred_rows)
        total_row_hits += hits
        if p["gold_kind"] == "interview" and not p["should_review"]:
            valid_interview_total += 1
            if p["schedule_exact"] and p["status"] == "accepted":
                valid_interview_exact += 1
        elif p["gold_kind"] == "general":
            fp_rows_from_general += len(pred_rows)
        elif p["should_review"]:
            fp_rows_from_review += len(pred_rows)

    sched_p = total_row_hits / total_returned_rows if total_returned_rows else None
    sched_r = total_row_hits / total_expected_rows if total_expected_rows else None
    sched_f1 = (2 * total_row_hits / (total_expected_rows + total_returned_rows)) if (total_expected_rows + total_returned_rows) else None

    # End-to-end digest schedule verification
    gold_digest_tuples = {
        (name, role.casefold(), iso)
        for p in predictions
        for name, role, iso in p["expected_rows"]
    }
    pred_digest_tuples = parse_digest_schedules(digest_outputs)
    digest_hits = len(gold_digest_tuples & pred_digest_tuples)
    digest_sched_p = digest_hits / len(pred_digest_tuples) if pred_digest_tuples else None
    digest_sched_r = digest_hits / len(gold_digest_tuples) if gold_digest_tuples else None
    digest_sched_f1 = (
        2 * digest_hits / (len(gold_digest_tuples) + len(pred_digest_tuples))
        if (gold_digest_tuples or pred_digest_tuples)
        else None
    )

    schedule_metrics = {
        "per_email": {
            "valid_interview_emails": valid_interview_total,
            "valid_interview_exact": valid_interview_exact,
            "valid_interview_exact_rate": valid_interview_exact / valid_interview_total if valid_interview_total else None,
            "correct_rows": total_row_hits,
            "expected_rows": total_expected_rows,
            "returned_rows": total_returned_rows,
            "precision": sched_p,
            "recall": sched_r,
            "f1": sched_f1,
            "false_positive_rows_from_general": fp_rows_from_general,
            "false_positive_rows_from_review": fp_rows_from_review,
        },
        "digest_end_to_end": {
            "gold_unique_slots": len(gold_digest_tuples),
            "predicted_unique_slots": len(pred_digest_tuples),
            "matched_slots": digest_hits,
            "precision": digest_sched_p,
            "recall": digest_sched_r,
            "f1": digest_sched_f1,
            "schedule_digest_groups": len(digest_schedule_keys),
            "gold_schedule_groups": len({p["gold_group"] for p in predictions if p["gold_kind"] == "interview" and not p["should_review"]}),
        },
    }

    # 3. General summary fact retention (with explicit limitations)
    gen_total_emails = 0
    gen_accepted_as_general = 0
    gen_total_facts = 0
    gen_retained_facts = 0
    gen_digest_retained_facts = 0
    gen_cond_total_facts = 0
    gen_cond_retained_facts = 0
    gen_all_facts_emails = 0
    thai_gen_emails = 0
    thai_script_retained = 0

    for rec, p in zip(dataset, predictions):
        if rec["kind"] != "general":
            continue
        gen_total_emails += 1
        req_facts = rec["required_facts"]
        gen_total_facts += len(req_facts)
        if rec["language"] == "th":
            thai_gen_emails += 1

        if p["status"] == "accepted" and p["predicted_kind"] == "general" and p["actual_summary"]:
            gen_accepted_as_general += 1
            gen_cond_total_facts += len(req_facts)
            norm_sum = norm_text(p["actual_summary"])
            digest_text = digest_general_by_key.get(p["actual_group_keys"][0], "")
            norm_dig = norm_text(digest_text)
            fact_details = []
            retained_here = 0
            digest_retained_here = 0
            for rf in req_facts:
                matched_alias = next((a for a in rf["any_of"] if norm_text(a) in norm_sum), None)
                matched_digest = any(norm_text(a) in norm_dig for a in rf["any_of"])
                hit = matched_alias is not None
                if hit:
                    retained_here += 1
                if matched_digest:
                    digest_retained_here += 1
                fact_details.append({
                    "label": rf["label"],
                    "retained": hit,
                    "matched_alias": matched_alias,
                    "retained_in_digest": matched_digest,
                })
            p["fact_checks"] = fact_details
            p["facts_retained"] = retained_here
            p["facts_total"] = len(req_facts)
            gen_retained_facts += retained_here
            gen_cond_retained_facts += retained_here
            gen_digest_retained_facts += digest_retained_here
            if retained_here == len(req_facts):
                gen_all_facts_emails += 1
            if rec["language"] == "th" and THAI_CHAR_RE.search(p["actual_summary"]):
                thai_script_retained += 1
        else:
            p["fact_checks"] = [{"label": rf["label"], "retained": False, "matched_alias": None, "retained_in_digest": False} for rf in req_facts]
            p["facts_retained"] = 0
            p["facts_total"] = len(req_facts)

    fact_retention = {
        "general_emails": gen_total_emails,
        "accepted_as_general": gen_accepted_as_general,
        "facts_retained": gen_retained_facts,
        "facts_total": gen_total_facts,
        "micro_retention_rate": gen_retained_facts / gen_total_facts if gen_total_facts else None,
        "digest_facts_retained": gen_digest_retained_facts,
        "digest_micro_retention_rate": gen_digest_retained_facts / gen_total_facts if gen_total_facts else None,
        "conditional_facts_retained": gen_cond_retained_facts,
        "conditional_facts_total": gen_cond_total_facts,
        "conditional_retention_rate": gen_cond_retained_facts / gen_cond_total_facts if gen_cond_total_facts else None,
        "all_facts_email_count": gen_all_facts_emails,
        "all_facts_email_rate": gen_all_facts_emails / gen_total_emails if gen_total_emails else None,
        "thai_general_emails": thai_gen_emails,
        "thai_script_preserved": thai_script_retained,
        "limitations": FACT_RETENTION_LIMITATIONS,
    }

    # 4. Kind confusion matrix & Review metrics
    confusion = Counter()
    for p in predictions:
        gold_bucket = "review_expected" if p["should_review"] else p["gold_kind"]
        pred_bucket = "rejected_review" if p["status"] == "rejected" else p["predicted_kind"]
        confusion[f"{gold_bucket} -> {pred_bucket}"] += 1

    review_expected_total = sum(1 for p in predictions if p["should_review"])
    review_tp = sum(1 for p in predictions if p["should_review"] and p["status"] == "rejected")
    review_fn = sum(1 for p in predictions if p["should_review"] and p["status"] == "accepted")
    review_fp_general = sum(1 for p in predictions if not p["should_review"] and p["gold_kind"] == "general" and p["status"] == "rejected")
    review_fp_interview = sum(1 for p in predictions if not p["should_review"] and p["gold_kind"] == "interview" and p["status"] == "rejected")

    review_metrics = {
        "total_flagged_review": len(unresolved_keys),
        "expected_review_emails": review_expected_total,
        "expected_review_caught": review_tp,
        "expected_review_missed": review_fn,
        "expected_review_catch_rate": review_tp / review_expected_total if review_expected_total else None,
        "unexpected_review_total": review_fp_general + review_fp_interview,
        "unexpected_review_general": review_fp_general,
        "unexpected_review_interview": review_fp_interview,
        "kind_confusion": dict(sorted(confusion.items())),
    }

    # 5. Runtime & Model Calls
    latencies = [p["seconds"] for p in predictions]
    call_counts = [p["calls"] for p in predictions]
    runtime_metrics = {
        "total_wall_seconds": round(total_wall_seconds, 3),
        "total_model_calls": sum(call_counts),
        "emails_with_1_call": sum(1 for c in call_counts if c == 1),
        "emails_with_2_plus_calls": sum(1 for c in call_counts if c >= 2),
        "emails_with_0_calls": sum(1 for c in call_counts if c == 0),
        "transport_or_schema_errors": sum(1 for p in predictions if p["transport_or_schema_error"]),
        "per_email_latency": compute_latency_stats(latencies),
    }

    # 6. Per-category summary
    by_category: dict[str, dict] = {}
    for cat in sorted({p["category"] for p in predictions}):
        sub = [p for p in predictions if p["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "accepted": sum(1 for p in sub if p["status"] == "accepted"),
            "rejected": sum(1 for p in sub if p["status"] == "rejected"),
            "predicted_general": sum(1 for p in sub if p["predicted_kind"] == "general"),
            "predicted_interview": sum(1 for p in sub if p["predicted_kind"] == "interview"),
            "schedule_exact": sum(1 for p in sub if p["gold_kind"] == "interview" and not p["should_review"] and p["schedule_exact"] and p["status"] == "accepted"),
            "facts_retained": sum(p.get("facts_retained", 0) for p in sub),
            "facts_total": sum(p.get("facts_total", 0) for p in sub),
            "calls": sum(p["calls"] for p in sub),
        }

    # 7. Group-level mapping (gold group -> predicted keys, and predicted key -> gold groups)
    gold_to_pred: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pred_to_gold: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p in predictions:
        gg = p["gold_group"] or "REVIEW_EXPECTED"
        if not p["actual_group_keys"]:
            gold_to_pred[gg]["REJECTED"] += 1
        else:
            for pk in p["actual_group_keys"]:
                gold_to_pred[gg][pk] += 1
                pred_to_gold[pk][gg] += 1

    # 8. Structured failure examples
    failures = {
        "unexpected_reviews": [
            {
                "id": p["id"],
                "category": p["category"],
                "gold_kind": p["gold_kind"],
                "gold_group": p["gold_group"],
                "subject": p["subject"],
                "error_type": p["error_type"],
                "error_reason": p["error_reason"],
            }
            for p in predictions
            if not p["should_review"] and p["status"] == "rejected"
        ],
        "missed_expected_reviews": [
            {
                "id": p["id"],
                "category": p["category"],
                "subject": p["subject"],
                "predicted_kind": p["predicted_kind"],
                "actual_group_keys": p["actual_group_keys"],
                "actual_rows": p["actual_rows"],
                "actual_summary": p["actual_summary"],
            }
            for p in predictions
            if p["should_review"] and p["status"] == "accepted"
        ],
        "kind_misclassifications": [
            {
                "id": p["id"],
                "category": p["category"],
                "gold_kind": p["gold_kind"],
                "predicted_kind": p["predicted_kind"],
                "subject": p["subject"],
                "actual_group_keys": p["actual_group_keys"],
                "actual_rows": p["actual_rows"],
                "actual_summary": p["actual_summary"],
            }
            for p in predictions
            if not p["should_review"] and p["status"] == "accepted" and p["predicted_kind"] != p["gold_kind"]
        ],
        "split_gold_groups": {
            gg: dict(counts)
            for gg, counts in sorted(gold_to_pred.items())
            if gg != "REVIEW_EXPECTED" and (len(counts) > 1 or "REJECTED" in counts)
        },
        "merged_predicted_groups": {
            pk: dict(counts)
            for pk, counts in sorted(pred_to_gold.items())
            if len(counts) > 1
        },
        "schedule_row_failures": [
            {
                "id": p["id"],
                "category": p["category"],
                "subject": p["subject"],
                "status": p["status"],
                "error_reason": p["error_reason"],
                "expected_rows": p["expected_rows"],
                "actual_rows": p["actual_rows"],
                "missing_rows": p["schedule_missing_rows"],
                "extra_rows": p["schedule_extra_rows"],
            }
            for p in predictions
            if not p["schedule_exact"]
        ],
        "general_fact_misses": [
            {
                "id": p["id"],
                "category": p["category"],
                "language": p["language"],
                "subject": p["subject"],
                "status": p["status"],
                "predicted_kind": p["predicted_kind"],
                "actual_summary": p["actual_summary"],
                "missed_facts": [fc["label"] for fc in p.get("fact_checks", []) if not fc["retained"]],
            }
            for p in predictions
            if p["gold_kind"] == "general" and p.get("facts_retained", 0) < p.get("facts_total", 0)
        ],
    }

    return {
        "benchmark": "all_mail_inbox_pipeline",
        "model": ex.OLLAMA_MODEL,
        "dataset_path": "data/inbox-benchmark.json",
        "dataset_sha256": dataset_sha256,
        "dataset_size": len(dataset),
        "grouping": grouping,
        "confusable_pairs": confusable_checks,
        "schedule": schedule_metrics,
        "general_fact_retention": fact_retention,
        "review": review_metrics,
        "runtime": runtime_metrics,
        "by_category": by_category,
        "group_mapping": {
            "gold_to_predicted": {k: dict(v) for k, v in sorted(gold_to_pred.items())},
            "predicted_to_gold": {k: dict(v) for k, v in sorted(pred_to_gold.items())},
            "total_gold_groups": len({p["gold_group"] for p in predictions if p["gold_group"] is not None}),
            "total_predicted_groups": len(digest_keys),
            "predicted_schedule_groups": len(digest_schedule_keys),
            "predicted_general_groups": len(digest_general_by_key),
        },
        "failures": failures,
        "digests": digest_serialized,
        "predictions": predictions,
    }


def run_benchmark(dataset_path: Path, predictions_path: Path, out_path: Path) -> dict:
    dataset, dataset_sha256 = load_dataset(dataset_path)
    prepared = []
    for rec in dataset:
        raw = build_mime_bytes(rec)
        key = hashlib.sha256(raw).hexdigest() + ":mail-ai-v1"
        prepared.append((rec, raw, key))

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(":memory:")
    real_read_email = assistant.read_email
    real_post = requests.post

    incremental_records: list[dict] = []
    current_idx = {"i": 0}
    call_counter = {"count": 0}

    def counted_post(*args, **kwargs):
        call_counter["count"] += 1
        return real_post(*args, **kwargs)

    def write_checkpoint() -> None:
        checkpoint = {
            "model": ex.OLLAMA_MODEL,
            "dataset_sha256": dataset_sha256,
            "completed": len(incremental_records),
            "total": len(prepared),
            "predictions": incremental_records,
        }
        predictions_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")

    def observed_read_email(subject: str, body: str):
        idx = current_idx["i"]
        current_idx["i"] += 1
        rec, _, key = prepared[idx]
        start_calls = call_counter["count"]
        t0 = time.perf_counter()
        result_payload = None
        exc_caught = None
        try:
            result_payload = real_read_email(subject, body)
            return result_payload
        except Exception as exc:
            exc_caught = exc
            raise
        finally:
            elapsed = round(time.perf_counter() - t0, 3)
            calls = call_counter["count"] - start_calls
            if exc_caught is not None:
                err_type = type(exc_caught).__name__
                err_reason = str(exc_caught)
                transport_err = isinstance(exc_caught, requests.RequestException) or err_reason.startswith("Invalid Ollama response") or err_reason.startswith("Invalid structured output")
                entry = {
                    "id": rec["id"],
                    "storage_key": key,
                    "gold_kind": rec["kind"],
                    "category": rec["category"],
                    "language": rec["language"],
                    "gold_group": rec["gold_group"],
                    "should_review": rec["should_review"],
                    "subject": rec["subject"],
                    "expected_rows": rec["expected_rows"],
                    "status": "rejected",
                    "predicted_kind": None,
                    "raw_topic": None,
                    "actual_group_keys": [],
                    "actual_group_titles": [],
                    "actual_rows": [],
                    "actual_summary": None,
                    "error_type": err_type,
                    "error_reason": err_reason,
                    "transport_or_schema_error": transport_err,
                    "calls": calls,
                    "seconds": elapsed,
                }
                status_tag = f"REVIEW({err_type})"
            elif not result_payload:
                entry = {
                    "id": rec["id"],
                    "storage_key": key,
                    "gold_kind": rec["kind"],
                    "category": rec["category"],
                    "language": rec["language"],
                    "gold_group": rec["gold_group"],
                    "should_review": rec["should_review"],
                    "subject": rec["subject"],
                    "expected_rows": rec["expected_rows"],
                    "status": "rejected",
                    "predicted_kind": None,
                    "raw_topic": None,
                    "actual_group_keys": [],
                    "actual_group_titles": [],
                    "actual_rows": [],
                    "actual_summary": None,
                    "error_type": "ValueError",
                    "error_reason": "Empty schedule",
                    "transport_or_schema_error": False,
                    "calls": calls,
                    "seconds": elapsed,
                }
                status_tag = "REVIEW(Empty)"
            elif "rows" in result_payload:
                rows = [list(r) for r in result_payload["rows"]]
                seen_roles: dict[str, str] = {}
                for _, role, _ in rows:
                    seen_roles.setdefault(role.casefold(), role)
                gkeys = [f"schedule:{rk}" for rk in seen_roles]
                gtitles = list(seen_roles.values())
                entry = {
                    "id": rec["id"],
                    "storage_key": key,
                    "gold_kind": rec["kind"],
                    "category": rec["category"],
                    "language": rec["language"],
                    "gold_group": rec["gold_group"],
                    "should_review": rec["should_review"],
                    "subject": rec["subject"],
                    "expected_rows": rec["expected_rows"],
                    "status": "accepted",
                    "predicted_kind": "interview",
                    "raw_topic": None,
                    "actual_group_keys": gkeys,
                    "actual_group_titles": gtitles,
                    "actual_rows": rows,
                    "actual_summary": None,
                    "error_type": "",
                    "error_reason": "",
                    "transport_or_schema_error": False,
                    "calls": calls,
                    "seconds": elapsed,
                }
                status_tag = f"INTERVIEW({len(rows)} rows -> {gtitles})"
            else:
                raw_topic = result_payload["topic"]
                title = mail_summary.topic_key(raw_topic)
                gkey = f"topic:{title.casefold()}"
                entry = {
                    "id": rec["id"],
                    "storage_key": key,
                    "gold_kind": rec["kind"],
                    "category": rec["category"],
                    "language": rec["language"],
                    "gold_group": rec["gold_group"],
                    "should_review": rec["should_review"],
                    "subject": rec["subject"],
                    "expected_rows": rec["expected_rows"],
                    "status": "accepted",
                    "predicted_kind": "general",
                    "raw_topic": raw_topic,
                    "actual_group_keys": [gkey],
                    "actual_group_titles": [title],
                    "actual_rows": [],
                    "actual_summary": result_payload["summary"],
                    "error_type": "",
                    "error_reason": "",
                    "transport_or_schema_error": False,
                    "calls": calls,
                    "seconds": elapsed,
                }
                status_tag = f"GENERAL({title})"

            incremental_records.append(entry)
            write_checkpoint()
            print(
                f"[{len(incremental_records):03d}/{len(prepared)}] {rec['id']} "
                f"gold={rec['gold_group'] or 'REVIEW'} -> {status_tag} "
                f"(calls={calls}, {elapsed:.2f}s)",
                flush=True,
            )

    wall_start = time.perf_counter()
    try:
        with patch.object(requests, "post", side_effect=counted_post), patch.object(
            assistant, "read_email", side_effect=observed_read_email
        ):
            unresolved = assistant.ingest(db, (raw for _, raw, _ in prepared), "ai")
            digest_outputs = list(assistant.digests(db, None))
    finally:
        total_wall = time.perf_counter() - wall_start

    # Double-check SQLite active rows match our observed accepted records
    stored_by_key = {
        k: json.loads(payload)
        for k, payload in db.execute(
            "SELECT mail.id, mail.rows FROM mail JOIN active USING(id) ORDER BY mail.rowid"
        )
    }
    db.close()

    if len(stored_by_key) + len(unresolved) != len(prepared):
        raise RuntimeError(
            f"SQLite accounting mismatch: {len(stored_by_key)} stored + {len(unresolved)} unresolved != {len(prepared)}"
        )
    for entry in incremental_records:
        in_db = entry["storage_key"] in stored_by_key
        in_unres = entry["storage_key"] in unresolved
        if entry["status"] == "accepted" and not in_db:
            raise RuntimeError(f"Accepted record missing from SQLite active snapshot: {entry['id']}")
        if entry["status"] == "rejected" and not in_unres:
            raise RuntimeError(f"Rejected record missing from unresolved set: {entry['id']}")

    report = evaluate_results(
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        predictions=incremental_records,
        digest_outputs=digest_outputs,
        unresolved_keys=unresolved,
        total_wall_seconds=total_wall,
    )
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data" / "inbox-benchmark.json")
    parser.add_argument("--predictions", type=Path, default=root / "results" / "inbox-predictions.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "inbox-evaluation.json")
    args = parser.parse_args()

    report = run_benchmark(args.dataset, args.predictions, args.out)
    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    print("Dataset SHA-256:", report["dataset_sha256"])
    print("Grouping overall:", json.dumps(report["grouping"]["overall"], indent=2))
    print("Schedule:", json.dumps(report["schedule"], indent=2))
    print("General fact retention:", json.dumps({k: v for k, v in report["general_fact_retention"].items() if k != "limitations"}, indent=2))
    print("Review:", json.dumps(report["review"], indent=2))
    print("Runtime:", json.dumps(report["runtime"], indent=2))


if __name__ == "__main__":
    main()
