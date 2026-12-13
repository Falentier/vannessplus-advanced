"""Tests for root evaluate_retrieval helper scoring."""
import json
import unittest
from unittest.mock import Mock, patch

if __package__ and "." in __package__:
    from .. import retrieval as ret
    from .. import evaluate_retrieval as evr
else:
    import retrieval as ret
    import evaluate_retrieval as evr


def _fake_ollama_response(payload: dict) -> Mock:
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"message": {"content": json.dumps(payload, ensure_ascii=False)}}
    return resp


class TestEvaluateRetrievalHelpers(unittest.TestCase):
    @patch(f"{ret.__name__}.requests.post")
    def test_evaluate_retrieval_run_computes_all_metrics(self, mock_post):
        dataset = [
            {
                "id": "t_01",
                "from": "a@example.test",
                "to": "team@example.test",
                "date": "Mon, 10 Aug 2026 09:00:00 +0700",
                "subject": "Project Alpha - Kickoff",
                "body": "Hi team,\nProject Alpha budget is 500,000 THB.\nBest, A",
                "content_type": "plain",
                "kind": "general",
                "category": "general_project_group",
                "language": "en",
                "gold_group": "gen:alpha",
                "should_review": False,
                "expected_rows": [],
                "required_facts": [{"label": "budget", "any_of": ["500,000"]}],
            },
            {
                "id": "t_02",
                "from": "b@example.test",
                "to": "team@example.test",
                "date": "Tue, 11 Aug 2026 09:00:00 +0700",
                "subject": "Re: Project Alpha status update - 2026-08-11",
                "body": "Project Alpha milestone moves to 25 Aug.",
                "content_type": "plain",
                "kind": "general",
                "category": "general_project_group",
                "language": "en",
                "gold_group": "gen:alpha",
                "should_review": False,
                "expected_rows": [],
                "required_facts": [{"label": "date", "any_of": ["25 Aug"]}],
            },
            {
                "id": "t_03",
                "from": "hr@example.test",
                "to": "team@example.test",
                "date": "Wed, 12 Aug 2026 09:00:00 +0700",
                "subject": "Interview Appointment for Data Engineer on 20 Aug 2026",
                "body": "Confirmed candidate: Niran at 10:00.",
                "content_type": "plain",
                "kind": "interview",
                "category": "interview_prose_en",
                "language": "en",
                "gold_group": "sched:de",
                "should_review": False,
                "expected_rows": [["Niran", "Data Engineer", "2026-08-20T10:00:00+07:00"]],
                "required_facts": [],
            },
        ]

        def fake_post(url, json=None, timeout=None):
            schema_title = json["format"].get("title", "")
            if schema_title == "RerankPartition":
                return _fake_ollama_response({
                    "items": [
                        {"unit_id": "U0", "kind": "general", "cluster_id": "alpha", "canonical_title": "Project Alpha", "reason": ""},
                        {"unit_id": "U1", "kind": "general", "cluster_id": "alpha", "canonical_title": "Project Alpha", "reason": ""},
                    ]
                })
            if schema_title == "GeneralGroupSynthesis":
                return _fake_ollama_response({
                    "title": "Project Alpha",
                    "bullets": ["Budget is 500,000 THB; milestone moves to 25 Aug."],
                    "conflicts_or_flags": [],
                    "email_statuses": [
                        {"email_id": 0, "status": "included", "has_embedded_instructions": False, "review_reason": ""},
                        {"email_id": 1, "status": "included", "has_embedded_instructions": False, "review_reason": ""},
                    ],
                })
            return _fake_ollama_response({
                "canonical_role": "Data Engineer",
                "email_decisions": [{"email_id": 2, "disposition": "valid_schedule", "reason": ""}],
                "appointments": [
                    {"email_id": 2, "name": "Niran", "role": "Data Engineer", "date": "2026-08-20", "time": "10:00", "evidence": "Confirmed candidate: Niran at 10:00."}
                ],
            })

        mock_post.side_effect = fake_post
        raw_msgs = [evr.ev_base.build_mime_bytes(r) for r in dataset]
        details = ret.summarize_detailed(raw_msgs)
        report = evr.evaluate_retrieval_run(dataset, "dummysha", details, baseline=None)

        self.assertEqual(report["candidate_retrieval"]["overall"]["final_undirected_recall_at_5"], 1.0)
        self.assertEqual(report["grouping"]["overall"]["pairwise_f1"], 1.0)
        self.assertEqual(report["schedule"]["digest_end_to_end"]["f1"], 1.0)
        self.assertEqual(report["general_fact_retention"]["digest_micro_retention_rate"], 1.0)
        self.assertLess(report["compression"]["overall_bullet_ratio"], 0.8)


if __name__ == "__main__":
    unittest.main()
