import contextlib
import imaplib
import io
import os
import requests
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

try:
    from advanced import assistant, extract
except ImportError:
    import assistant
    import extract


class RetrievalCLI(unittest.TestCase):
    def test_ollama_chat_url_normalizes_host_and_path(self):
        self.assertEqual(extract.ollama_chat_url(" "), "http://localhost:11434/api/chat")
        self.assertEqual(extract.ollama_chat_url("127.0.0.1:11500/"), "http://127.0.0.1:11500/api/chat")
        self.assertEqual(extract.ollama_chat_url("https://localhost/api/chat/"), "https://localhost/api/chat")

    def test_ollama_unavailable_stops_both_modes_with_one_message(self):
        for mode in ("retrieval", "ai"):
            with self.subTest(mode=mode), \
                 patch.object(sys, "argv", ["assistant.py", "--mode", mode]), \
                 patch.object(extract.requests, "post", side_effect=requests.ConnectionError("HTTPConnectionPool")) as post, \
                 self.assertRaises(SystemExit) as caught:
                assistant.main()
            post.assert_called_once()
            self.assertIn("Cannot connect to Ollama", caught.exception.code)
            self.assertNotIn("HTTPConnectionPool", caught.exception.code)

    def test_imap_errors_exit_cleanly_when_consuming_mail(self):
        def failing_inbox(*, all_mail):
            yield b"Subject: First\n\nPartial scan"
            raise error

        for error in (ConnectionRefusedError("Connection refused"),
                      imaplib.IMAP4.error("Login failed"),
                      RuntimeError("Search failed")):
            with self.subTest(error=error), \
                 patch.object(sys, "argv", ["assistant.py", "--imap"]), \
                 patch.object(assistant, "inbox", failing_inbox), \
                 self.assertRaises(SystemExit) as caught:
                assistant.main()
            self.assertEqual(caught.exception.code, f"IMAP scan failed ({error})")

    def test_imap_poll_retries_after_an_error(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["assistant.py", "--imap", "--poll", "30"]), \
             patch.object(assistant, "inbox", side_effect=[ConnectionRefusedError("Connection refused"), [], KeyboardInterrupt]) as inbox, \
             patch.object(assistant.time, "sleep") as sleep, \
             contextlib.redirect_stderr(output), self.assertRaises(KeyboardInterrupt):
            assistant.main()
        self.assertEqual(inbox.call_count, 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(30,), (30,)])
        self.assertIn("Retrying in 30 seconds.", output.getvalue())

    def test_imap_configuration_checked_before_opening_db(self):
        with patch.object(sys, "argv", ["assistant.py", "--imap", "--mode", "ai"]), \
             patch.dict(os.environ, {"IMAP_HOST": "", "IMAP_USER": "", "IMAP_PASSWORD": ""}), \
             patch.object(assistant.sqlite3, "connect") as connect, \
             self.assertRaises(SystemExit) as caught:
            assistant.main()
        connect.assert_not_called()
        self.assertIn("Missing required IMAP environment variable", caught.exception.code)

    def test_full_batch_and_general_summary(self):
        messages = [b"Subject: Atlas\n\nFirst", b"Subject: Re: Atlas\n\nSecond"]
        mod_name = f"{assistant.__package__}.retrieval" if assistant.__package__ else "retrieval"
        module = ModuleType(mod_name)
        def summarize(batch, *, search, cutoff=None, return_details=False):
            self.assertEqual(search, "ann")
            self.assertIsNotNone(cutoff)
            self.assertEqual(list(batch), messages)
            digests_out = [(None, "Atlas\nJoint summary")]
            return (digests_out, {"review_items": []}) if return_details else digests_out
        module.summarize = Mock(side_effect=summarize)
        output = io.StringIO()
        with patch.dict(sys.modules, {mod_name: module}), \
             patch.object(sys, "argv", ["assistant.py", "--mode", "retrieval", "--imap"]), \
             patch.object(assistant, "inbox", return_value=iter(messages)) as inbox, \
             patch.object(assistant, "ingest", side_effect=AssertionError), \
             contextlib.redirect_stdout(output):
            assistant.main()
        inbox.assert_called_once_with(all_mail=True)
        module.summarize.assert_called_once()
        self.assertIn("Atlas\nJoint summary", output.getvalue())

    def test_send_blocked_before_inbox_access(self):
        with patch.object(sys, "argv", ["assistant.py", "--mode", "retrieval", "--imap", "--send"]), \
             patch.object(assistant, "inbox", side_effect=AssertionError), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            assistant.main()
        self.assertEqual(caught.exception.code, 2)

    def test_retrieval_review_items_trigger_exit_1(self):
        messages = [b"Subject: Cancelled interview\n\nCancelled"]
        mod_name = f"{assistant.__package__}.retrieval" if assistant.__package__ else "retrieval"
        module = ModuleType(mod_name)
        module.summarize = Mock(return_value=([], {"review_items": [{"email_idx": 0, "reason": "cancelled"}]}))
        output = io.StringIO()
        with patch.dict(sys.modules, {mod_name: module}), \
             patch.object(sys, "argv", ["assistant.py", "--mode", "retrieval"]), \
             patch.object(assistant, "demo", return_value=iter(messages)), \
             contextlib.redirect_stdout(output), \
             self.assertRaises(SystemExit) as caught:
            assistant.main()
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("Review required", output.getvalue())
