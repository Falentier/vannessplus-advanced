"""Read-only email I/O and SQLite cache helpers for standalone Advanced mode."""
import hashlib
import imaplib
import json
import os
from datetime import datetime
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr

import requests

try:
    from .extract import extract, is_interview_subject
except ImportError:
    from extract import extract, is_interview_subject


def demo():
    # Keep the assignment's literal subjects, including the ordinal and comma spacing.
    for role, date_text, rows in [
        ("AI Engineer", "31th Jul, 2026", [("Pim", "09:00")]),
        ("AI Engineer", "30th Jul, 2026", [("Nan", "14:00"), ("Kit", "10:00")]),
        ("Sales & Marketing Trainee", "30th Jul ,2026", [("May", "11:00")]),
    ]:
        cells = "".join(f"<tr><td>{n}</td><td>{role}</td><td>{t}</td></tr>" for n, t in rows)
        yield (
            f"Subject: Interview Appointment for {role} on {date_text}\n"
            "Content-Type: text/html; charset=utf-8\n\n"
            f"<table><tr><th>Name</th><th>Position</th><th>Time</th></tr>{cells}</table>"
        ).encode()


def imap_settings():
    keys = ("IMAP_HOST", "IMAP_USER", "IMAP_PASSWORD")
    settings = tuple(os.environ.get(key, "") for key in keys)
    missing = [key for key, value in zip(keys, settings) if not value.strip()]
    if missing:
        raise ValueError(f"Missing required IMAP environment variable(s): {', '.join(missing)}")
    return settings


def inbox(all_mail=False):
    allowed = {s.strip().casefold() for s in os.environ.get("IMAP_SENDERS", "").split(",") if s.strip()}
    if not all_mail and not allowed:
        raise ValueError("Set IMAP_SENDERS for the interview-only inbox.")
    host, user, password = imap_settings()
    with imaplib.IMAP4_SSL(host, timeout=30) as client:
        client.login(user, password)
        if client.select("INBOX", readonly=True)[0] != "OK":
            raise RuntimeError("Cannot select inbox")
        status, ids = client.uid("search", None, "ALL")
        if status != "OK":
            raise RuntimeError("Search failed")
        for uid in ids[0].split():
            if not all_mail:
                status, headers = client.uid("fetch", uid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)])")
                if status != "OK" or not headers or not isinstance(headers[0], tuple):
                    raise RuntimeError("Header fetch failed")
                msg = BytesParser(policy=policy.default).parsebytes(headers[0][1], headersonly=True)
                sender = parseaddr(str(msg.get("From", "")))[1].casefold()
                if sender not in allowed or not is_interview_subject(str(msg.get("Subject", ""))):
                    continue
            status, data = client.uid("fetch", uid, "(BODY.PEEK[])")
            if status != "OK" or not isinstance(data[0], tuple):
                raise RuntimeError("Fetch failed")
            yield data[0][1]


def ingest(db, messages, mode, *, reader=None):
    """Build a snapshot from a complete scan. Retain cached rows for replay."""
    unresolved = set()
    db.execute("CREATE TABLE IF NOT EXISTS mail(id TEXT PRIMARY KEY, rows TEXT)")
    db.execute("CREATE TEMP TABLE IF NOT EXISTS active(id TEXT PRIMARY KEY)")
    current = set()
    for raw in messages:
        key = hashlib.sha256(raw).hexdigest()
        if reader is not None:
            key += ":mail-ai-v1"
        if db.execute("SELECT 1 FROM mail WHERE id=?", (key,)).fetchone():
            current.add(key)
            continue
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        subject = str(msg.get("Subject", ""))
        if reader is None and not is_interview_subject(subject):
            continue
        try:
            part = msg.get_body(preferencelist=("html", "plain"))
            if reader is not None:
                rows = reader(subject, part.get_content() if part else "")
            elif not part:
                raise ValueError("Missing body")
            else:
                rows = extract(subject, part.get_content(), mode)
            if not rows:
                raise ValueError("Empty schedule")
        except (ValueError, LookupError, requests.RequestException) as exc:
            print("Review required", key[:12], type(exc).__name__)
            unresolved.add(key)
            continue
        with db:
            db.execute("INSERT INTO mail VALUES (?,?)", (key, json.dumps(rows)))
        current.add(key)
    with db:
        db.execute("DELETE FROM active")
        db.executemany("INSERT INTO active VALUES (?)", ((key,) for key in current))
    return unresolved


def records_for_scan(db):
    records = []
    for (payload,) in db.execute(
        "SELECT mail.rows FROM mail JOIN active USING(id) ORDER BY mail.rowid"
    ):
        record = json.loads(payload)
        records.append(record if isinstance(record, dict) else {"rows": record})
    return records


def grouped(readings, cutoff=None):
    schedules = {}
    for record in readings:
        if "rows" in record:
            for name, role, iso in record["rows"]:
                start = datetime.fromisoformat(iso)
                if cutoff and start < cutoff:
                    continue
                _, slots = schedules.setdefault(role.casefold(), (role, set()))
                slots.add((start, name))
    for title, slots in schedules.values():
        lines = [f"{title} · {len(slots)} · Bangkok time"]
        lines.extend(f"{dt:%d %b %Y %H:%M}  {name}" for dt, name in sorted(slots))
        yield title, "\n".join(lines)
