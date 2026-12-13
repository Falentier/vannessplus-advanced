"""Live benchmark harness for the retrieval-first pipeline (advanced.retrieval).

Runs live local Ollama qwen3:8b inference on all 120 frozen emails from
data/inbox-benchmark.json serialized as real MIME bytes. Supplies zero gold labels
or benchmark metadata to advanced.retrieval, reuses evaluate_inbox scoring helpers,
saves resumable checkpoints, fresh predictions, group digests, and JSON metrics
comparing against baseline results/inbox-evaluation.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
from typing import Any

if __package__:
    from . import evaluate_inbox as ev_base
else:
    import evaluate_inbox as ev_base
if __package__:
    from . import extract as ex
else:
    import extract as ex
if __package__:
    from . import retrieval as ret
else:
    import retrieval as ret

RETRIEVAL_FACT_LIMITATIONS = [
    "Lexical substring matching over frozen alias sets cannot credit semantically valid paraphrases or cross-language translations absent from the pre-frozen alias list.",
    "Substring presence checks recall of key tokens in the final group digest, not factual attribution accuracy or absence of subtle synthesis errors.",
    "Because retrieval-first synthesis condenses 3-5 emails per group into 1-6 concise deduplicated bullets, multi-document compression trades verbatim length for conciseness.",
    "Fact aliases are frozen prior to evaluation and never tuned to observed model outputs.",
]


def _compute_candidate_recall_slice(
    indices: list[int],
    gold_groups: dict[int, str | None],
    cand_by_idx: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    idx_set = set(indices)
    # Undirected gold same-group pairs within this slice
    gold_pairs: list[tuple[int, int]] = []
    for a_pos in range(len(indices)):
        i = indices[a_pos]
        gi = gold_groups[i]
        if gi is None:
            continue
        for b_pos in range(a_pos + 1, len(indices)):
            j = indices[b_pos]
            if gold_groups[j] == gi:
                gold_pairs.append((i, j))

    # Build lookup sets
    t1_sets = {i: set(cand_by_idx[i]["tier1_top5"]) for i in indices}
    final_sets = {i: {c["target_idx"] for c in cand_by_idx[i]["candidates"]} for i in indices}

    # Connected components on undirected final Top-5 graph (within slice)
    adj: dict[int, set[int]] = {i: set() for i in indices}
    for i in indices:
        for j in final_sets[i]:
            if j in idx_set:
                adj[i].add(j)
                adj[j].add(i)
    comp_id: dict[int, int] = {}
    cid = 0
    for node in indices:
        if node in comp_id:
            continue
        stack = [node]
        comp_id[node] = cid
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in comp_id:
                    comp_id[nb] = cid
                    stack.append(nb)
        cid += 1

    t1_dir_hits = 0
    t1_undir_hits = 0
    fin_dir_hits = 0
    fin_undir_hits = 0
    cc_hits = 0
    tier2_recovered = 0

    for i, j in gold_pairs:
        t1_ij = j in t1_sets[i]
        t1_ji = i in t1_sets[j]
        fin_ij = j in final_sets[i]
        fin_ji = i in final_sets[j]
        if t1_ij:
            t1_dir_hits += 1
        if t1_ji:
            t1_dir_hits += 1
        if t1_ij or t1_ji:
            t1_undir_hits += 1
        if fin_ij:
            fin_dir_hits += 1
        if fin_ji:
            fin_dir_hits += 1
        if fin_ij or fin_ji:
            fin_undir_hits += 1
        if (fin_ij or fin_ji) and not (t1_ij or t1_ji):
            tier2_recovered += 1
        if comp_id[i] == comp_id[j]:
            cc_hits += 1

    n_pairs = len(gold_pairs)
    n_dir = 2 * n_pairs
    fallback_count = sum(1 for i in indices if cand_by_idx[i]["used_body_fallback"])
    avg_cands = (
        sum(len(cand_by_idx[i]["candidates"]) for i in indices) / len(indices)
        if indices
        else 0.0
    )

    return {
        "emails": len(indices),
        "gold_undirected_pairs": n_pairs,
        "tier1_directed_recall_at_5": t1_dir_hits / n_dir if n_dir else None,
        "tier1_undirected_recall_at_5": t1_undir_hits / n_pairs if n_pairs else None,
        "final_directed_recall_at_5": fin_dir_hits / n_dir if n_dir else None,
        "final_undirected_recall_at_5": fin_undir_hits / n_pairs if n_pairs else None,
        "connected_component_upper_bound_recall": cc_hits / n_pairs if n_pairs else None,
        "tier2_recovered_undirected_pairs": tier2_recovered,
        "emails_using_body_fallback": fallback_count,
        "body_fallback_rate": fallback_count / len(indices) if indices else 0.0,
        "avg_candidates_per_email": round(avg_cands, 3),
    }


def _compute_baseline_compression(dataset: list[dict], baseline: dict) -> dict[str, Any]:
    """Compute apples-to-apples general digest compression metrics on baseline results."""
    by_id = {r["id"]: r for r in dataset}
    plain_chars_by_id: dict[str, int] = {}
    plain_norm_by_id: dict[str, str] = {}
    for rec in dataset:
        if rec["kind"] != "general":
            continue
        raw = ev_base.build_mime_bytes(rec)
        parsed = ret.parse_mime_messages([raw])[0]
        plain_chars_by_id[rec["id"]] = len(parsed.plain_body)
        plain_norm_by_id[rec["id"]] = ev_base.norm_text(parsed.plain_body)

    total_in = 0
    total_bullet = 0
    total_full = 0
    verbatim_hits = 0
    accepted_gen = 0
    group_ratios: list[float] = []
    multi_ratios: list[float] = []
    single_ratios: list[float] = []

    preds_by_group: dict[str, list[dict]] = defaultdict(list)
    for p in baseline.get("predictions", []):
        if p.get("gold_kind") == "general" and p.get("status") == "accepted" and p.get("predicted_kind") == "general":
            accepted_gen += 1
            gk = p["actual_group_keys"][0]
            preds_by_group[gk].append(p)
            body_norm = plain_norm_by_id.get(p["id"], "")
            sum_norm = ev_base.norm_text(p.get("actual_summary") or "")
            if body_norm and (body_norm in sum_norm or sum_norm in body_norm) and len(sum_norm) >= 0.85 * len(body_norm):
                verbatim_hits += 1

    digests_by_key = {d["group_key"]: d["body"] for d in baseline.get("digests", []) if d.get("kind") == "general"}
    for gk, members in preds_by_group.items():
        in_chars = sum(plain_chars_by_id[m["id"]] for m in members)
        dbody = digests_by_key.get(gk, "")
        lines = dbody.splitlines()
        bullet_chars = len("\n".join(lines[1:])) if len(lines) > 1 else 0
        full_chars = len(dbody)
        total_in += in_chars
        total_bullet += bullet_chars
        total_full += full_chars
        if in_chars > 0:
            ratio = bullet_chars / in_chars
            group_ratios.append(ratio)
            if len(members) >= 2:
                multi_ratios.append(ratio)
            else:
                single_ratios.append(ratio)

    return {
        "accepted_general_emails": accepted_gen,
        "total_input_body_chars": total_in,
        "total_digest_bullet_chars": total_bullet,
        "total_digest_full_chars": total_full,
        "overall_bullet_ratio": round(total_bullet / total_in, 4) if total_in else None,
        "overall_full_ratio": round(total_full / total_in, 4) if total_in else None,
        "median_group_ratio": round(statistics.median(group_ratios), 4) if group_ratios else None,
        "median_multi_email_group_ratio": round(statistics.median(multi_ratios), 4) if multi_ratios else None,
        "median_singleton_ratio": round(statistics.median(single_ratios), 4) if single_ratios else None,
        "verbatim_copy_through_emails": verbatim_hits,
        "verbatim_copy_through_rate": round(verbatim_hits / accepted_gen, 4) if accepted_gen else None,
    }


def evaluate_retrieval_run(
    dataset: list[dict],
    dataset_sha256: str,
    details: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    digests_out: list[tuple[str | None, str]] = details["digests"]
    email_details: list[dict[str, Any]] = details["emails"]
    cand_details: list[dict[str, Any]] = details["candidates"]
    cand_by_idx = {c["email_idx"]: c for c in cand_details}

    # Build digest lookup maps from real advanced.retrieval.summarize output
    digest_general_by_key: dict[str, str] = {}
    digest_schedule_keys: set[str] = set()
    digest_serialized: list[dict[str, Any]] = []
    for title, body in digests_out:
        if title is None:
            first_line = body.splitlines()[0] if body else ""
            gkey = f"topic:{first_line.casefold()}"
            digest_general_by_key[gkey] = body
            digest_serialized.append({"kind": "general", "group_key": gkey, "title": first_line, "body": body})
        else:
            gkey = f"schedule:{title.casefold()}"
            digest_schedule_keys.add(gkey)
            digest_serialized.append({"kind": "schedule", "group_key": gkey, "title": title, "body": body})

    # Merge benchmark metadata with predictions (strictly after inference!)
    predictions: list[dict[str, Any]] = []
    parsed_plain_by_idx: dict[int, str] = {}
    for idx, (rec, ed) in enumerate(zip(dataset, email_details)):
        raw = ev_base.build_mime_bytes(rec)
        parsed = ret.parse_mime_messages([raw])[0]
        parsed_plain_by_idx[idx] = parsed.plain_body
        predictions.append(
            {
                "idx": idx,
                "id": rec["id"],
                "content_hash": ed["content_hash"],
                "gold_kind": rec["kind"],
                "category": rec["category"],
                "language": rec["language"],
                "gold_group": rec["gold_group"],
                "should_review": rec["should_review"],
                "subject": rec["subject"],
                "normalized_subject": ed["normalized_subject"],
                "expected_rows": rec["expected_rows"],
                "status": ed["status"],
                "predicted_kind": ed["predicted_kind"],
                "actual_group_keys": ed["actual_group_keys"],
                "actual_group_titles": ed["actual_group_titles"],
                "actual_rows": ed["actual_rows"],
                "review_reason": ed.get("review_reason", ""),
                "reached_qwen": ed["reached_qwen"],
                "has_injection_pattern": ed["has_injection_pattern"],
                "plain_body_chars": ed["plain_body_chars"],
                "used_body_fallback": cand_by_idx[idx]["used_body_fallback"],
                "candidates": cand_by_idx[idx]["candidates"],
            }
        )

    # Verify tracked actual grouping keys exactly match real summarize() output keys
    tracked_keys = {k for p in predictions for k in p["actual_group_keys"]}
    digest_keys = set(digest_general_by_key.keys()) | digest_schedule_keys
    if tracked_keys != digest_keys:
        raise RuntimeError(
            f"Grouping key mismatch between tracked records and summarize() digests: {tracked_keys ^ digest_keys}"
        )

    # 1. Candidate Retrieval Recall@5
    gold_groups_by_idx = {i: rec["gold_group"] for i, rec in enumerate(dataset)}
    all_idxs = list(range(len(dataset)))
    gen_idxs = [i for i, rec in enumerate(dataset) if rec["kind"] == "general"]
    int_idxs = [i for i, rec in enumerate(dataset) if rec["kind"] == "interview"]
    candidate_retrieval = {
        "overall": _compute_candidate_recall_slice(all_idxs, gold_groups_by_idx, cand_by_idx),
        "general_only": _compute_candidate_recall_slice(gen_idxs, gold_groups_by_idx, cand_by_idx),
        "interview_only": _compute_candidate_recall_slice(int_idxs, gold_groups_by_idx, cand_by_idx),
    }

    # 2. Grouping metrics (reusing evaluate_inbox.compute_pairwise_metrics)
    grouping = {
        "overall": ev_base.compute_pairwise_metrics(predictions),
        "general_only": ev_base.compute_pairwise_metrics([p for p in predictions if p["gold_kind"] == "general"]),
        "interview_only": ev_base.compute_pairwise_metrics([p for p in predictions if p["gold_kind"] == "interview"]),
    }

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
        confusable_checks.append(
            {
                "group_a": g1,
                "group_b": g2,
                "group_a_keys": sorted(keys1),
                "group_b_keys": sorted(keys2),
                "leaked_keys": overlap,
                "separated": len(overlap) == 0,
            }
        )

    # 3. Schedule exact row P/R/F1 (per-email multiset + end-to-end digest via evaluate_inbox.parse_digest_schedules)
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
    sched_f1 = (
        2 * total_row_hits / (total_expected_rows + total_returned_rows)
        if (total_expected_rows + total_returned_rows)
        else None
    )

    gold_digest_tuples = {
        (name, role.casefold(), iso)
        for p in predictions
        for name, role, iso in p["expected_rows"]
    }
    pred_digest_tuples = ev_base.parse_digest_schedules(digests_out)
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
            "gold_schedule_groups": len(
                {p["gold_group"] for p in predictions if p["gold_kind"] == "interview" and not p["should_review"]}
            ),
        },
    }

    # 4. General lexical fact retention in FINAL group digest
    gen_total_emails = 0
    gen_accepted_as_general = 0
    gen_total_facts = 0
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

        if p["status"] == "accepted" and p["predicted_kind"] == "general" and p["actual_group_keys"]:
            gen_accepted_as_general += 1
            gen_cond_total_facts += len(req_facts)
            digest_text = digest_general_by_key.get(p["actual_group_keys"][0], "")
            norm_dig = ev_base.norm_text(digest_text)
            fact_details = []
            retained_here = 0
            for rf in req_facts:
                matched_alias = next((a for a in rf["any_of"] if ev_base.norm_text(a) in norm_dig), None)
                hit = matched_alias is not None
                if hit:
                    retained_here += 1
                fact_details.append(
                    {
                        "label": rf["label"],
                        "retained_in_digest": hit,
                        "matched_alias": matched_alias,
                    }
                )
            p["fact_checks"] = fact_details
            p["facts_retained"] = retained_here
            p["facts_total"] = len(req_facts)
            gen_digest_retained_facts += retained_here
            gen_cond_retained_facts += retained_here
            if retained_here == len(req_facts):
                gen_all_facts_emails += 1
            if rec["language"] == "th" and ev_base.THAI_CHAR_RE.search(digest_text):
                thai_script_retained += 1
        else:
            p["fact_checks"] = [
                {"label": rf["label"], "retained_in_digest": False, "matched_alias": None}
                for rf in req_facts
            ]
            p["facts_retained"] = 0
            p["facts_total"] = len(req_facts)

    fact_retention = {
        "general_emails": gen_total_emails,
        "accepted_as_general": gen_accepted_as_general,
        "digest_facts_retained": gen_digest_retained_facts,
        "facts_total": gen_total_facts,
        "digest_micro_retention_rate": gen_digest_retained_facts / gen_total_facts if gen_total_facts else None,
        "conditional_facts_retained": gen_cond_retained_facts,
        "conditional_facts_total": gen_cond_total_facts,
        "conditional_retention_rate": gen_cond_retained_facts / gen_cond_total_facts if gen_cond_total_facts else None,
        "all_facts_email_count": gen_all_facts_emails,
        "all_facts_email_rate": gen_all_facts_emails / gen_total_emails if gen_total_emails else None,
        "thai_general_emails": thai_gen_emails,
        "thai_script_preserved": thai_script_retained,
        "limitations": RETRIEVAL_FACT_LIMITATIONS,
    }

    # 5. Compression metrics on general groups
    gen_by_group: dict[str, list[dict]] = defaultdict(list)
    verbatim_copy_emails = 0
    for p in predictions:
        if p["gold_kind"] == "general" and p["status"] == "accepted" and p["predicted_kind"] == "general":
            gk = p["actual_group_keys"][0]
            gen_by_group[gk].append(p)
            dbody = digest_general_by_key.get(gk, "")
            plain_norm = ev_base.norm_text(parsed_plain_by_idx[p["idx"]])
            dig_norm = ev_base.norm_text(dbody)
            if plain_norm and plain_norm in dig_norm:
                verbatim_copy_emails += 1

    total_in_chars = 0
    total_bullet_chars = 0
    total_full_chars = 0
    group_ratios: list[float] = []
    multi_ratios: list[float] = []
    single_ratios: list[float] = []
    per_group_compression: list[dict[str, Any]] = []

    for gk, members in sorted(gen_by_group.items()):
        in_chars = sum(m["plain_body_chars"] for m in members)
        dbody = digest_general_by_key.get(gk, "")
        lines = dbody.splitlines()
        bullet_text = "\n".join(lines[1:]) if len(lines) > 1 else ""
        bullet_chars = len(bullet_text)
        full_chars = len(dbody)
        total_in_chars += in_chars
        total_bullet_chars += bullet_chars
        total_full_chars += full_chars
        ratio = bullet_chars / in_chars if in_chars else 0.0
        group_ratios.append(ratio)
        if len(members) >= 2:
            multi_ratios.append(ratio)
        else:
            single_ratios.append(ratio)
        per_group_compression.append(
            {
                "group_key": gk,
                "emails": len(members),
                "input_body_chars": in_chars,
                "digest_bullet_chars": bullet_chars,
                "digest_full_chars": full_chars,
                "bullet_ratio": round(ratio, 4),
            }
        )

    compression = {
        "accepted_general_emails": gen_accepted_as_general,
        "general_groups": len(gen_by_group),
        "total_input_body_chars": total_in_chars,
        "total_digest_bullet_chars": total_bullet_chars,
        "total_digest_full_chars": total_full_chars,
        "overall_bullet_ratio": round(total_bullet_chars / total_in_chars, 4) if total_in_chars else None,
        "overall_full_ratio": round(total_full_chars / total_in_chars, 4) if total_in_chars else None,
        "median_group_ratio": round(statistics.median(group_ratios), 4) if group_ratios else None,
        "mean_group_ratio": round(statistics.mean(group_ratios), 4) if group_ratios else None,
        "median_multi_email_group_ratio": round(statistics.median(multi_ratios), 4) if multi_ratios else None,
        "median_singleton_ratio": round(statistics.median(single_ratios), 4) if single_ratios else None,
        "min_group_ratio": round(min(group_ratios), 4) if group_ratios else None,
        "max_group_ratio": round(max(group_ratios), 4) if group_ratios else None,
        "verbatim_copy_through_emails": verbatim_copy_emails,
        "verbatim_copy_through_rate": round(verbatim_copy_emails / gen_accepted_as_general, 4)
        if gen_accepted_as_general
        else None,
        "by_group": per_group_compression,
    }

    # 6. Review metrics & confusion matrix
    confusion = Counter()
    reason_counts = Counter()
    for p in predictions:
        gold_bucket = "review_expected" if p["should_review"] else p["gold_kind"]
        pred_bucket = "rejected_review" if p["status"] == "rejected" else p["predicted_kind"]
        confusion[f"{gold_bucket} -> {pred_bucket}"] += 1
        if p["status"] == "rejected":
            reason_counts[p["review_reason"] or "unknown"] += 1

    review_expected_total = sum(1 for p in predictions if p["should_review"])
    review_tp = sum(1 for p in predictions if p["should_review"] and p["status"] == "rejected")
    review_fn = sum(1 for p in predictions if p["should_review"] and p["status"] == "accepted")
    review_fp_general = sum(
        1 for p in predictions if not p["should_review"] and p["gold_kind"] == "general" and p["status"] == "rejected"
    )
    review_fp_interview = sum(
        1 for p in predictions if not p["should_review"] and p["gold_kind"] == "interview" and p["status"] == "rejected"
    )

    review_metrics = {
        "total_flagged_review": sum(1 for p in predictions if p["status"] == "rejected"),
        "expected_review_emails": review_expected_total,
        "expected_review_caught": review_tp,
        "expected_review_missed": review_fn,
        "expected_review_catch_rate": review_tp / review_expected_total if review_expected_total else None,
        "unexpected_review_total": review_fp_general + review_fp_interview,
        "unexpected_review_general": review_fp_general,
        "unexpected_review_interview": review_fp_interview,
        "kind_confusion": dict(sorted(confusion.items())),
        "review_reason_counts": dict(sorted(reason_counts.items())),
        "non_blocking_review_warnings": details["review_warnings"],
    }

    # 7. Runtime & calls
    rt = details["runtime"]
    runtime_metrics = {
        "total_wall_seconds": rt["total_wall_seconds"],
        "retrieval_seconds": rt["retrieval_seconds"],
        "stage3_calls": rt["stage3_calls"],
        "stage3_seconds": rt["stage3_seconds"],
        "stage4_general_calls": rt["stage4_general_calls"],
        "stage4_general_seconds": rt["stage4_general_seconds"],
        "stage4_schedule_calls": rt["stage4_schedule_calls"],
        "stage4_schedule_seconds": rt["stage4_schedule_seconds"],
        "stage4_retry_calls": rt["stage4_retry_calls"],
        "stage4_retry_seconds": rt["stage4_retry_seconds"],
        "total_model_calls": rt["total_model_calls"],
        "emails_reaching_qwen": rt["emails_reaching_qwen"],
        "transport_or_schema_errors": rt["transport_or_schema_errors"],
        "per_call_latency": ev_base.compute_latency_stats(rt["call_latencies"]),
        "stage3_stats": details["stage3_stats"],
    }

    # 8. Per-category summary
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({p["category"] for p in predictions}):
        sub = [p for p in predictions if p["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "accepted": sum(1 for p in sub if p["status"] == "accepted"),
            "rejected": sum(1 for p in sub if p["status"] == "rejected"),
            "predicted_general": sum(1 for p in sub if p["predicted_kind"] == "general"),
            "predicted_interview": sum(1 for p in sub if p["predicted_kind"] == "interview"),
            "schedule_exact": sum(
                1
                for p in sub
                if p["gold_kind"] == "interview"
                and not p["should_review"]
                and p["schedule_exact"]
                and p["status"] == "accepted"
            ),
            "facts_retained": sum(p.get("facts_retained", 0) for p in sub),
            "facts_total": sum(p.get("facts_total", 0) for p in sub),
        }

    # 9. Group-level mapping & failure lists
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

    failures = {
        "unexpected_reviews": [
            {
                "id": p["id"],
                "category": p["category"],
                "gold_kind": p["gold_kind"],
                "gold_group": p["gold_group"],
                "subject": p["subject"],
                "review_reason": p["review_reason"],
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
                "review_reason": p["review_reason"],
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
                "actual_group_keys": p["actual_group_keys"],
                "missed_facts": [fc["label"] for fc in p.get("fact_checks", []) if not fc["retained_in_digest"]],
            }
            for p in predictions
            if p["gold_kind"] == "general" and p.get("facts_retained", 0) < p.get("facts_total", 0)
        ],
    }

    baseline_comparison = None
    if baseline is not None:
        base_comp = _compute_baseline_compression(dataset, baseline)
        baseline_comparison = {
            "baseline_path": "results/inbox-evaluation.json",
            "baseline_dataset_sha256": baseline.get("dataset_sha256"),
            "same_frozen_dataset": baseline.get("dataset_sha256") == dataset_sha256,
            "grouping_overall_f1": {
                "baseline": baseline["grouping"]["overall"]["pairwise_f1"],
                "retrieval": grouping["overall"]["pairwise_f1"],
            },
            "grouping_overall_coverage": {
                "baseline": baseline["grouping"]["overall"]["coverage"],
                "retrieval": grouping["overall"]["coverage"],
            },
            "grouping_general_f1": {
                "baseline": baseline["grouping"]["general_only"]["pairwise_f1"],
                "retrieval": grouping["general_only"]["pairwise_f1"],
            },
            "grouping_interview_f1": {
                "baseline": baseline["grouping"]["interview_only"]["pairwise_f1"],
                "retrieval": grouping["interview_only"]["pairwise_f1"],
            },
            "schedule_row_f1": {
                "baseline": baseline["schedule"]["per_email"]["f1"],
                "retrieval": schedule_metrics["per_email"]["f1"],
            },
            "schedule_digest_f1": {
                "baseline": baseline["schedule"]["digest_end_to_end"]["f1"],
                "retrieval": schedule_metrics["digest_end_to_end"]["f1"],
            },
            "general_digest_fact_retention": {
                "baseline": baseline["general_fact_retention"]["digest_micro_retention_rate"],
                "retrieval": fact_retention["digest_micro_retention_rate"],
            },
            "review_expected_caught": {
                "baseline": baseline["review"]["expected_review_caught"],
                "retrieval": review_metrics["expected_review_caught"],
            },
            "review_unexpected_total": {
                "baseline": baseline["review"]["unexpected_review_total"],
                "retrieval": review_metrics["unexpected_review_total"],
            },
            "compression": {
                "baseline": base_comp,
                "retrieval": {k: v for k, v in compression.items() if k != "by_group"},
            },
            "runtime_wall_seconds": {
                "baseline": baseline["runtime"]["total_wall_seconds"],
                "retrieval": runtime_metrics["total_wall_seconds"],
            },
            "total_model_calls": {
                "baseline": baseline["runtime"]["total_model_calls"],
                "retrieval": runtime_metrics["total_model_calls"],
            },
        }

    return {
        "benchmark": "retrieval_first_inbox_pipeline",
        "pipeline_version": ret.PIPELINE_VERSION,
        "model": ex.OLLAMA_MODEL,
        "dataset_path": "data/inbox-benchmark.json",
        "dataset_sha256": dataset_sha256,
        "dataset_size": len(dataset),
        "candidate_retrieval": candidate_retrieval,
        "grouping": grouping,
        "confusable_pairs": confusable_checks,
        "schedule": schedule_metrics,
        "general_fact_retention": fact_retention,
        "compression": compression,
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
        "baseline_comparison": baseline_comparison,
        "failures": failures,
        "digests": digest_serialized,
        "predictions": predictions,
    }


def run_benchmark(
    dataset_path: Path,
    checkpoint_path: Path,
    predictions_path: Path,
    out_path: Path,
    baseline_path: Path | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    dataset, dataset_sha256 = ev_base.load_dataset(dataset_path)
    raw_messages = [ev_base.build_mime_bytes(rec) for rec in dataset]

    if fresh and checkpoint_path.exists():
        checkpoint_path.unlink()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    details = ret.summarize_detailed(
        raw_messages,
        checkpoint_path=checkpoint_path,
        verbose=True,
    )

    # Confirm public summarize() entrypoint matches identical digests (using saved checkpoint)
    public_digests = ret.summarize(raw_messages, checkpoint_path=checkpoint_path)
    if public_digests != details["digests"]:
        raise RuntimeError("Public summarize() output differed from summarize_detailed() digests")

    # Save fresh predictions + group digests artifact
    pred_artifact = {
        "pipeline_version": ret.PIPELINE_VERSION,
        "model": ex.OLLAMA_MODEL,
        "dataset_sha256": dataset_sha256,
        "dataset_size": len(dataset),
        "digests": [
            {"title": t, "body": b} for t, b in details["digests"]
        ],
        "groups": details["groups"],
        "emails": details["emails"],
        "candidates": details["candidates"],
        "review_items": details["review_items"],
        "review_warnings": details["review_warnings"],
        "runtime": details["runtime"],
    }
    predictions_path.write_text(
        json.dumps(pred_artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    baseline = None
    if baseline_path is not None and baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    report = evaluate_retrieval_run(
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        details=details,
        baseline=baseline,
    )
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data" / "inbox-benchmark.json")
    parser.add_argument("--checkpoint", type=Path, default=root / "results" / "retrieval-checkpoint.json")
    parser.add_argument("--predictions", type=Path, default=root / "results" / "retrieval-predictions.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "retrieval-evaluation.json")
    parser.add_argument("--baseline", type=Path, default=root / "results" / "inbox-evaluation.json")
    parser.add_argument("--fresh", action="store_true", help="Delete any existing checkpoint before running.")
    args = parser.parse_args()

    report = run_benchmark(
        dataset_path=args.dataset,
        checkpoint_path=args.checkpoint,
        predictions_path=args.predictions,
        out_path=args.out,
        baseline_path=args.baseline,
        fresh=args.fresh,
    )
    print("\n=== RETRIEVAL BENCHMARK COMPLETE ===", flush=True)
    print("Dataset SHA-256:", report["dataset_sha256"])
    print("Candidate Retrieval:", json.dumps(report["candidate_retrieval"]["overall"], indent=2))
    print("Grouping overall:", json.dumps(report["grouping"]["overall"], indent=2))
    print("Schedule:", json.dumps(report["schedule"], indent=2))
    print(
        "General fact retention:",
        json.dumps({k: v for k, v in report["general_fact_retention"].items() if k != "limitations"}, indent=2),
    )
    print(
        "Compression:",
        json.dumps({k: v for k, v in report["compression"].items() if k != "by_group"}, indent=2),
    )
    print("Review:", json.dumps(report["review"], indent=2))
    print("Runtime:", json.dumps(report["runtime"], indent=2))


if __name__ == "__main__":
    main()
