import sqlite3
import unittest
from unittest.mock import patch
try:
    from advanced import assistant
except ImportError:
    import assistant


class AllMail(unittest.TestCase):
    @patch(f"{assistant.__name__}.read_email")
    def test_all_mail_uses_ai_before_filtering(self, read):
        read.side_effect = [
            {"topic": "Project Atlas", "summary": "Design approved."},
            {"topic": "Project Atlas update", "summary": "Ships Monday."},
            {"topic": "Project Orion", "summary": "Budget approved."},
        ]
        raw = [f"Subject: {s}\n\nText".encode() for s in
               ("Project Atlas", "Re: Project Atlas", "Project Orion")]
        for _ in range(2):
            self.assertFalse(assistant.ingest(self.db, raw, "ai"))
        self.assertEqual(read.call_count, 3)
        self.assertEqual(list(assistant.digests(self.db, None)), [
            (None, "Project Atlas\n- Design approved.\n- Ships Monday."),
            (None, "Project Orion\n- Budget approved.")])

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

