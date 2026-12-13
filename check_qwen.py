"""Opt-in live Qwen3 8B integration checks. Only synthetic data goes to localhost."""
import sqlite3
import unittest
from email.message import EmailMessage

if __package__:
    from .assistant import demo, digests, ingest
else:
    from assistant import demo, digests, ingest
if __package__:
    from .extract import extract
else:
    from extract import extract


class LiveQwen(unittest.TestCase):
    def test_all_mail(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        messages = list(demo())
        for subject, body in [
            ("Project Atlas update - 2026-07-30", "The design is approved."),
            ("Re: Project Atlas update - 2026-07-31", "The prototype ships Monday."),
        ]:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg.set_content(body)
            messages.append(msg.as_bytes())
        self.assertFalse(ingest(db, messages, "ai"))
        summaries = list(digests(db, None))
        print(summaries)
        self.assertEqual(len(summaries), 3)
        notes = dict(summaries)[None].lower()
        for word in ("atlas", "design", "monday"):
            self.assertIn(word, notes)

    subject = "Interview Appointment for AI Engineer on 30th Jul, 2026"

    def test_pdf_example(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.assertFalse(ingest(db, demo(), "ai"))
        self.assertEqual(dict(digests(db, None)), {
            "AI Engineer": "AI Engineer · 3 · Bangkok time\n30 Jul 2026 10:00  Kit\n"
                           "30 Jul 2026 14:00  Nan\n31 Jul 2026 09:00  Pim",
            "Sales & Marketing Trainee": "Sales & Marketing Trainee · 1 · Bangkok time\n"
                                         "30 Jul 2026 11:00  May",
        })

    def test_thai(self):
        body = ("<table><tr><th>ชื่อผู้สมัคร</th><th>ตำแหน่ง</th><th>เวลา</th></tr>"
                "<tr><td>สมชาย ใจดี</td><td>AI Engineer</td><td>10:00</td></tr></table>")
        self.assertEqual(extract(self.subject, body, "ai"),
                         [("สมชาย ใจดี", "AI Engineer", "2026-07-30T10:00:00+07:00")])

    def test_prose_fallback(self):
        body = "Hi team,\nPlease interview Kit at 10:00 and Nan at 2:00 PM.\n"
        self.assertCountEqual(extract(self.subject, body, "auto"), [
            ("Kit", "AI Engineer", "2026-07-30T10:00:00+07:00"),
            ("Nan", "AI Engineer", "2026-07-30T14:00:00+07:00"),
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
