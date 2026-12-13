from email.message import EmailMessage
import json
from pathlib import Path
import unittest

try:
    from advanced.entity_index import EntityIndex
    from advanced.retrieval import parse_mime_messages, _build_micro_units
except ImportError:
    from entity_index import EntityIndex
    from retrieval import parse_mime_messages, _build_micro_units


def make_email(sender, subject, body):
    message = EmailMessage()
    message["From"] = sender
    message["Subject"] = subject
    message.set_content(body)
    return message.as_bytes()


class EntitySearchTests(unittest.TestCase):
    def test_repeated_frame_does_not_override_variable_entity(self):
        msgs = [make_email("sender@example.test", "A new notice from " + name,
                           "Here is the latest update. Read it in your portal.")
                for name in ("Acorn","Bamboo","Cedar","Acorn")]
        index = EntityIndex(parse_mime_messages(msgs))
        self.assertFalse(index.can_join([0,3],[1]))
        self.assertTrue(index.can_join([0],[3]))

    def test_mixed_neighbors(self):
        rows = json.loads((Path(__file__).resolve().with_name("mixed-inbox.json")).read_bytes())
        mail = parse_mime_messages([make_email(*r[1:]) for r in rows])
        for approximate in (False, True):
            index = EntityIndex(mail, approximate)
            neighbors = [{n.target_idx for n in item.candidates} for item in index.candidates()]
            self.assertIn(10, neighbors[2])
            self.assertNotIn(6, neighbors[2])
            self.assertNotIn(3, neighbors[2])
            self.assertNotIn(8, neighbors[0])
            self.assertNotIn(5, neighbors[1])
            self.assertIn(7, neighbors[1])

    def test_identical_subject_different_order_in_body(self):
        mail = parse_mime_messages([make_email("a@example.test","Payment confirmation",body)
            for body in ("Order #321 paid", "Details enclosed", "Order #322 paid")])
        index = EntityIndex(mail)
        groups, _ = _build_micro_units(mail,index)
        self.assertEqual(len(groups),2)
        self.assertFalse(index.can_join([1,0],[2]))

    def test_masked_placeholders_not_matching_evidence(self):
        mail = parse_mime_messages([make_email("a@example.test","[PERSON] [ID]", "[NUMBER]")
                                    for _ in range(3)])
        index = EntityIndex(mail)
        self.assertFalse(index.can_join([0],[1]))
        self.assertTrue(all(not c.candidates for c in index.candidates()))

    def test_explicit_rfc_thread_links_preserved_across_subject_change(self):
        m1 = EmailMessage()
        m1["From"] = "a@example.test"
        m1["Subject"] = "Q3 Roadmap Kickoff"
        m1["Message-ID"] = "<m1@example.test>"
        m1.set_content("Initial notes for Phoenix.")
        m2 = EmailMessage()
        m2["From"] = "b@example.test"
        m2["Subject"] = "Quick follow-up"
        m2["Message-ID"] = "<m2@example.test>"
        m2["In-Reply-To"] = "<m1@example.test>"
        m2.set_content("Sounds good, confirmed.")
        index = EntityIndex(parse_mime_messages([m1.as_bytes(), m2.as_bytes()]), approximate=False)
        self.assertTrue(index.can_join([0], [1]))
        cands = index.candidates()
        self.assertIn(1, [c.target_idx for c in cands[0].candidates])
        self.assertIn(0, [c.target_idx for c in cands[1].candidates])
