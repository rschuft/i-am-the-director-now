"""The check before a push: nothing private in what would be pushed.

    python -I scripts\\check_outgoing.py <clone> && git -C <clone> push origin HEAD:refs/heads/<branch>

It reads every line of ``git diff origin/main..HEAD`` in the clone: added, context and deleted lines, and the diff's
own headers. These are findings:

* a Windows user's folder (written with either kind of slash) or the Windows folder for application data, in upper or
  lower case;
* anything shaped like a Hugging Face token;
* that token's prefix in any other place, in upper or lower case, except in the reviewed names (:data:`NAMES`), each
  only as written, in its own case and as a whole word: the two that ``imagegen/detect.py`` uses; ltx-core's prefix of
  the byte tensors packed into a text encoder (its value, the prefix followed by ``asset__``, and its upper-case
  constant ending in ``ASSET_TENSOR_PREFIX``), which ``models/text_encoder_code.py`` and its tests use; the doctor's
  constant for the sign-in command (ending in ``LOGIN``) and its sign-in check (the method and its cached value, ending
  in ``logged_in``); and the Hub's environment variables that ``models/downloader.py`` and the doctor set or name
  (ending in ``HOME``, ``HUB_CACHE``, ``XET_CACHE``, ``XET_CHUNK_CACHE_SIZE_BYTES`` and ``HUB_DISABLE_TELEMETRY``).
  None of them is a secret; a token beside one of them, or joined onto one, is still a finding.

It exits 0 when there is nothing to report, and 1 for a finding, an empty diff or anything that goes wrong (it fails
closed). For each finding it prints the line's number in the diff, what kind of line it is and its file, never its
text, so a real token is not copied into a log.

The words it looks for are put together below, so neither this file nor its tests contain them: a push that changes
them passes its own check.
"""

from __future__ import annotations

import re
import subprocess
import sys

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SHOWN = 40  # findings printed at most

PREFIX = "h" + "f" + "_"
FOLDERS = {"c:" + "\\" + "users": "a Windows user's folder", "c:" + "/" + "users": "a Windows user's folder",
           "app" + "data": "the application data folder"}  # fmt: skip
NAMES = (
    PREFIX + "record", PREFIX.upper() + "CACHE",  # imagegen/detect.py
    PREFIX.upper() + "ASSET_TENSOR_PREFIX",  # ltx-core's constant (models/text_encoder_code.py)
    PREFIX.upper() + "LOGIN", PREFIX + "logged_in", "_" + PREFIX + "logged_in",  # doctor.py
    PREFIX.upper() + "HOME", PREFIX.upper() + "HUB_CACHE", PREFIX.upper() + "XET_CACHE",  # models/downloader.py
    PREFIX.upper() + "XET_CHUNK_CACHE_SIZE_BYTES", PREFIX.upper() + "HUB_DISABLE_TELEMETRY",  # and the doctor
)
REVIEWED = re.compile(r"\b(" + "|".join(re.escape(name) for name in NAMES) + r")\b|\b" + PREFIX + "asset__")
TOKEN = re.compile(PREFIX + "[A-Za-z0-9]{20,}")
WORDS = re.compile("|".join(re.escape(word) for word in (*FOLDERS, PREFIX)), re.IGNORECASE)


def findings_in(line: str) -> list[str]:
    """What is wrong with one line of the diff, in plain words (empty: nothing)."""
    low = line.lower()
    found = [what for word, what in FOLDERS.items() if word in low]
    if TOKEN.search(line):
        found.append("something shaped like a Hugging Face token")
    elif PREFIX in REVIEWED.sub("", line).lower():
        found.append("the Hugging Face token prefix")
    return found


def places(lines: list[str]) -> list[str]:
    """Where each line of the diff is: its kind and its file (with any word the check looks for hidden)."""
    found, file, in_hunk = [], "", False
    for line in lines:
        if line.startswith("diff --git "):
            file, in_hunk = WORDS.sub("***", line.rpartition(" b/")[2]), False
        elif line.startswith("@@"):
            in_hunk = True
        kinds = {"+": "an added line", "-": "a deleted line", " ": "a context line"}
        kind = kinds.get(line[:1], "a header line") if in_hunk else "a header line"
        found.append(f"{kind} of {file}")
    return found


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(errors="backslashreplace")  # a file name may not fit the console's encoding
    if not argv:
        print("CHECK FAILED: name the clone to check: python -I scripts\\check_outgoing.py <clone>")
        return 1
    try:
        done = subprocess.run(["git", "-C", argv[0], "diff", "origin/main..HEAD"], capture_output=True, check=False,
                              creationflags=NO_WINDOW)  # fmt: skip
    except OSError as exc:
        print(f"CHECK FAILED: git did not start ({type(exc).__name__})")
        return 1
    if done.returncode != 0:
        said = WORDS.sub("***", done.stderr.decode("utf-8", errors="replace").strip())
        print(f"CHECK FAILED: git diff ended with exit code {done.returncode}: {said[-400:]}")
        return 1
    text = done.stdout.decode("utf-8", errors="replace")
    if not text.strip():
        print("CHECK FAILED: the diff is empty, so there is nothing to push")
        return 1
    lines = text.splitlines()
    where = places(lines)
    found = [(number, what) for number, line in enumerate(lines, 1) for what in findings_in(line)]
    if found:
        for number, what in found[:SHOWN]:
            print(f"FOUND {what}: line {number} of the diff, {where[number - 1]}")
        print(f"CHECK FAILED: {len(found)} finding(s) in git diff origin/main..HEAD; nothing may be pushed")
        return 1
    reviewed = sum(1 for line in lines if PREFIX in line.lower())
    print(f"CHECK OK: {len(lines)} diff lines; {reviewed} line(s) with only reviewed names")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
