"""Local preview of all email. Never sends LINE messages."""
import argparse
import imaplib
import sqlite3
import sys
import time
from pathlib import Path
from datetime import datetime
from os import name as os_name
from zoneinfo import ZoneInfo

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    try:
        from . import mail_io as io_mod
        from .extract import OllamaUnavailableError
        from .mail_io import demo, inbox
        from .mail_summary import grouped, read_email
    except ImportError:
        import mail_io as io_mod
        from extract import OllamaUnavailableError
        from mail_io import demo, inbox
        from mail_summary import grouped, read_email
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required Python package '{exc.name}'. "
        "Install dependencies first:\n"
        "  python -m pip install -r requirements.txt"
    ) from None


def ingest(db, messages, mode="ai"):
    return io_mod.ingest(db, messages, mode, reader=read_email if mode=="ai" else None)


def digests(db, cutoff):
    yield from grouped(io_mod.records_for_scan(db), cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--folder")
    source.add_argument("--imap", action="store_true")
    parser.add_argument("--mode", choices=["retrieval", "ai"], default="retrieval")
    parser.add_argument("--search", choices=["ann","exact","legacy"])
    parser.add_argument("--poll", type=int, default=0)
    parser.add_argument("--db", default="schedule.sqlite")
    args = parser.parse_args()
    if args.search and args.mode != "retrieval":
        parser.error("--search requires --mode retrieval")
    if args.poll and (not args.imap or args.poll < 30):
        parser.error("Polling requires --imap and at least 30 seconds")
    if args.folder is not None:
        folder = args.folder
        # A quoted path ending in a backslash can reach Python with a literal quote.
        if os_name == "nt" and folder.endswith('"'):
            folder = folder[:-1] + "\\"
        if os_name == "nt" and '"' in folder:
            parser.error('For a quoted --folder path on Windows, omit the trailing backslash.')
        args.folder = Path(folder)
        if not folder or not args.folder.is_dir():
            parser.error("Missing folder")
    if args.mode == "retrieval":
        try:
            try:
                from .retrieval import summarize
            except ImportError:
                from retrieval import summarize
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"Missing required Python package '{exc.name}'. "
                "Install dependencies first:\n"
                "  python -m pip install -r requirements.txt"
            ) from None
    else:
        db_path = args.db if args.imap else ":memory:"
        try:
            if args.imap:
                io_mod.imap_settings()
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(db_path)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        except (OSError, sqlite3.Error) as exc:
            raise SystemExit(f"Unable to open SQLite database {db_path!r} ({exc})") from None
    while True:
        try:
            messages = inbox(all_mail=True) if args.imap else demo()
            if args.folder:
                messages = (p.read_bytes() for p in sorted(args.folder.glob("*.eml")))
            cutoff = datetime.now(ZoneInfo("Asia/Bangkok")) if args.imap else None
            if args.mode == "retrieval":
                # Retrieval needs the entire current mailbox before summarization.
                result = summarize(messages, cutoff=cutoff, search=args.search or "ann", return_details=True)
                if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                    summaries, details = result
                    review_items = details.get("review_items") or []
                    for item in review_items:
                        if isinstance(item, dict):
                            print("Review required", item.get("email_idx", "?"), item.get("reason", ""))
                    unresolved = {
                        str(item.get("email_idx", i)) if isinstance(item, dict) else str(item)
                        for i, item in enumerate(review_items)
                    }
                else:
                    summaries, unresolved = result, set()
            else:
                unresolved = ingest(db, messages, args.mode)
                summaries = digests(db, cutoff)
            for _, body in summaries:
                print(body, end="\n\n")
        except (ValueError, OllamaUnavailableError) as exc:
            raise SystemExit(str(exc)) from None
        except sqlite3.Error as exc:
            raise SystemExit(f"SQLite database error ({exc})") from None
        except (OSError, imaplib.IMAP4.error, RuntimeError) as exc:
            if not args.imap:
                raise
            message = f"IMAP scan failed ({exc})"
            if not args.poll:
                raise SystemExit(message) from None
            print(f"{message}. Retrying in {args.poll} seconds.", file=sys.stderr, flush=True)
            time.sleep(args.poll)
            continue
        if not args.poll:
            if unresolved:
                raise SystemExit(1)
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
