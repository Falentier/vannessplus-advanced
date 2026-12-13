import json
import unittest
from unittest.mock import patch

if __package__ and "." in __package__:
    from .. import mail_summary
else:
    import mail_summary
if __package__ and "." in __package__:
    from ..mail_summary import read_email
else:
    from mail_summary import read_email
if __package__ and "." in __package__:
    from ..experiment import ROOT, choose, hybrid, score
else:
    from experiment import ROOT, choose, hybrid, score


class PromptExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.dev, cls.test = [
            json.loads((ROOT / "data/prompts" / f"{split}.json").read_text("utf8"))
            for split in ("train", "dev", "test")
        ]

    def test_separation(self):
        corpus = self.train + self.dev + self.test
        self.assertEqual(len({x["body"] for x in corpus}), len(corpus))
        topic_sets = [
            {x["answer"]["topic"].casefold() for x in self.train},
            {x["group"].casefold() for x in self.dev},
            {x["group"].casefold() for x in self.test},
        ]
        self.assertEqual(len(set.union(*topic_sets)), sum(map(len, topic_sets)))

    def test_dynamic_examples_exclude_target_labels(self):
        target = self.dev[0]
        altered = dict(target, group="Fake group", fact="Training leak")
        selection = choose(self.train, target, "dynamic")
        self.assertEqual(selection, choose(self.train, altered, "dynamic"))
        self.assertEqual(len(selection), 2)
        self.assertTrue(all(example in self.train for example in selection))

    @patch(f"{mail_summary.ex.__name__}.requests.post")
    def test_messages(self, post):
        post.return_value.json.return_value = {
            "message": {"content": json.dumps(self.train[0]["answer"])}}
        msg = self.dev[0]
        read_email(msg["subject"], msg["body"], examples=self.train[:2])
        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["system","user","assistant","user","assistant","user"])
        self.assertEqual(set(json.loads(messages[-1]["content"])), {"subject","body"})

    def test_rejection_is_not_overridden(self):
        rejected = {"review":"missing name"}
        self.assertEqual(hybrid("subject", "body", rejected), rejected)

    def test_missing_mail_loses_pair_and_fact(self):
        data = self.dev[:2]
        result = score(data, [{"topic":"Ferry","summary":"Dock 46."},{}])
        self.assertEqual(result["pair_f1"],0)
        self.assertEqual(result["facts"],1)
        self.assertEqual(result["review"],1)
