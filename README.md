# Advanced Email Assistant

Group related emails and summarize each group locally with Qwen3 8B and Ollama. The assistant can preview exported emails or a read-only IMAP inbox. It groups messages such as interview invitations, receipts, weather updates, and promotions, and sorts interview times by role.

## What you need

- [Python 3.12 or newer](https://www.python.org/downloads/). On Windows, select **Add python.exe to PATH** during installation and reopen PowerShell afterward.
- [Ollama](https://ollama.com/download). Open the app on Windows or macOS. On Linux, if Ollama is not already running, run `ollama serve` in a separate terminal and leave it open.
- Free disk space for the Python environment and the model. The `qwen3:8b` download is about 5.2 GB.

## Manual installation

[Download the ZIP](https://github.com/Falentier/vannessplus-advanced/archive/refs/heads/main.zip), extract it, and open a terminal in the extracted folder containing `requirements.txt`. If you have Git, you can clone the repository.

```sh
git clone https://github.com/Falentier/vannessplus-advanced.git
cd vannessplus-advanced
```

### Windows PowerShell

Run the commands one at a time from the project folder. If a command fails, see [Troubleshooting](#troubleshooting) before moving to the next one.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover

ollama list
ollama pull qwen3:8b
.\.venv\Scripts\python.exe -X utf8 assistant.py
```

Calling the virtual environment's Python directly works without changing PowerShell's script execution policy. The optional Windows shortcut `.\deploy.cmd` requires Ollama to be running. It checks or downloads the model before creating a new virtual environment, installing the dependencies, and running the offline tests. After setup, `.\run.cmd` runs the demo.

### macOS or Linux

```bash
python3 --version
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -B -X utf8 -m unittest discover

ollama list
ollama pull qwen3:8b
./.venv/bin/python -X utf8 assistant.py
```

If `python3 --version` shows an older Python, use the command for your installed Python 3.12 or newer, such as `python3.12`, to create the environment.

The manual test command should run 30 tests and end with `OK`. It uses mocked model responses and can run before Ollama is set up. An empty model list from `ollama list` is normal before the first download.

After the pull, the final command runs live inference on built-in synthetic emails. The verified Windows run took about 27 seconds. The terminal may show no output while Ollama loads the model and generates the digest. It should print separate **AI Engineer** and **Sales & Marketing Trainee** schedules in Bangkok time. The demo uses no email credentials.

## Use your own emails

### Exported email files

Export the original messages as `.eml` files and place them in one directory. The assistant reads the `*.eml` files directly inside that directory and skips subfolders. A folder with no matching files produces no output. If you create test emails by hand, save them as UTF-8 without a byte-order mark so the MIME reader can recognize the first email header. In Windows PowerShell 5.1, `Set-Content -Encoding UTF8` adds that mark.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -X utf8 assistant.py --folder ".\my emails"
```

```bash
# macOS or Linux
./.venv/bin/python -X utf8 assistant.py --folder "./my emails"
```

On Windows, put paths with spaces in quotes and omit the trailing backslash before the closing quote.

### Read-only IMAP inbox

Use your provider's IMAP host and credentials. Some providers require an app password. Set the values in your terminal session and replace the placeholders before running the command.

```powershell
# Windows PowerShell
$env:IMAP_HOST = "imap.example.com"
$env:IMAP_USER = "you@example.com"
$env:IMAP_PASSWORD = 'your-app-password'
.\.venv\Scripts\python.exe -X utf8 assistant.py --imap
```

```bat
:: Windows Command Prompt
set "IMAP_HOST=imap.example.com"
set "IMAP_USER=you@example.com"
set "IMAP_PASSWORD=your-app-password"
.\.venv\Scripts\python.exe -X utf8 assistant.py --imap
```

```bash
# macOS or Linux
export IMAP_HOST="imap.example.com"
export IMAP_USER="you@example.com"
export IMAP_PASSWORD='your-app-password'
./.venv/bin/python -X utf8 assistant.py --imap
```

IMAP opens `INBOX` read-only over TLS and fetches messages without marking them as read. The assistant prints the digest to your terminal. With the default Ollama endpoint, inference runs on your computer. Keep exported emails, credentials, and cached digests out of version control.

| Option | Behavior |
| --- | --- |
| `--mode retrieval` | Default. Group the inbox before summarizing. |
| `--search ann` | Default retrieval backend. Use HNSW to find candidates, then rerank with exact cosine similarity. |
| `--search exact` / `--search legacy` | Compare with exact search or the earlier TF-IDF method in retrieval mode. |
| `--mode ai` | Run the per-email baseline. |
| `--db preview.sqlite` | Set the local cache file for `--mode ai --imap`. The default is `schedule.sqlite`. |
| `--poll 300` | Repeat an IMAP scan every five minutes. The minimum is 30 seconds. Press Ctrl+C to stop. Use the per-email baseline to reuse cached readings. |
| `--help` | Show all command-line options. |

## Troubleshooting

| Problem | What to try |
| --- | --- |
| Python is missing or too old | Check `python --version` on Windows or `python3 --version` on macOS or Linux. Install Python 3.12 or newer and reopen the terminal. |
| `python` opens the Microsoft Store | Install Python with **Add python.exe to PATH** enabled. If Windows still opens the Store, search Start for **Manage app execution aliases**, disable the Store's Python aliases, and reopen PowerShell. |
| `venv` or `ensurepip` is unavailable on Linux | Install the virtual environment package for your Python version using your distribution's package manager, such as `python3-venv` for the default Python on Debian or Ubuntu. Then run the environment creation command again. |
| Dependencies are missing | Run the `pip install` command through the same virtual environment interpreter used for `assistant.py`. |
| A copied environment fails to start | Rename `.venv` to `.venv-old` and run the manual setup again from the project folder. |
| Ollama is unreachable | Start Ollama and run `ollama list` in the same terminal. The assistant uses `http://localhost:11434` by default. For a custom local port, set `$env:OLLAMA_HOST = "127.0.0.1:11500"` in PowerShell or `export OLLAMA_HOST=127.0.0.1:11500` on macOS or Linux, using your actual port. |
| Qwen3 8B is missing | Run `ollama pull qwen3:8b` and confirm that `ollama list` shows it. |
| The output says `Review required` | Check the source email for ambiguous, missing, or conflicting details, and confirm it is a valid MIME export. A one-shot run can print accepted summaries and still exit with code 1 when an email needs review. |

## How it works

1. The reader loads MIME messages and prepares the subject and body, stripping quoted replies where possible.
2. Entity-aware TF-IDF represents subjects, body text, and features such as job roles and invoice numbers. HNSW finds nearby candidates, and exact cosine similarity reranks them.
3. Clustering constraints keep distinct entities apart. Qwen3 8B reviews candidate groups and summarizes related messages together.
4. The assistant verifies interview dates, times, and names against source evidence before it consolidates and sorts the schedule.

The saved [synthetic benchmark](results/retrieval-report.md) used 120 emails. Pairwise grouping F1 increased from **83.87%** for the [per-email baseline](results/INBOX_EVALUATION.md) to **97.75%** for the retrieval-first pipeline. The retrieval-first run retained **92.5%** of the evaluated general-email facts. Review generated digests against the source when details matter.

To rerun the benchmarks, use the commands below while Ollama is running. The saved runs took about 15 minutes for the baseline and 11 minutes for retrieval. Expect the scripts to overwrite benchmark JSON files in `results/`. Save a copy first if you want to compare runs.

The examples use Windows PowerShell. On macOS or Linux, use `./.venv/bin/python` in place of the Windows Python path. The linked reports record earlier runs and may show commands and module paths from that project layout.

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate_inbox.py
.\.venv\Scripts\python.exe -X utf8 evaluate_retrieval.py --fresh
```
