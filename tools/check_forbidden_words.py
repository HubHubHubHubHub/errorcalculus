"""Check that no tracked file, and no commit (message, author, committer), matches a regular expression.

The expression is read from the environment variable FORBIDDEN_WORDS (case-insensitive). It is kept as a repository
secret, so that the list itself is not part of the repository. Without the variable the check fails, except for pull
requests (EVENT_NAME=pull_request), which receive no secrets and skip it with a notice.

Usage: FORBIDDEN_WORDS='...' python tools/check_forbidden_words.py
"""

import os
import re
import subprocess
import sys


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                          encoding="utf-8", errors="replace").stdout


def main():
    pattern = os.environ.get("FORBIDDEN_WORDS", "")
    if not pattern:
        if os.environ.get("EVENT_NAME") == "pull_request":
            print("FORBIDDEN_WORDS is not available to this pull request: check skipped")
            return 0
        print("FORBIDDEN_WORDS is not set (repository secret missing)")
        return 1
    rx = re.compile(pattern, re.IGNORECASE)
    hits = 0
    files = [name for name in git("ls-files", "-z").split("\0") if name]
    for name in files:
        if rx.search(name):
            print(f"file name: {name}")
            hits += 1
        try:
            with open(name, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        for i, line in enumerate(lines, 1):
            if rx.search(line):
                print(f"{name}:{i}")
                hits += 1
    log = git("log", "--all", "--format=%H%x00%an <%ae>%x00%cn <%ce>%x00%B%x01")
    for record in filter(str.strip, log.split("\x01")):
        commit, *fields = record.strip().split("\x00")
        for field in fields:
            if rx.search(field):
                print(f"commit {commit[:12]}")
                hits += 1
                break
    for tag in filter(None, git("for-each-ref", "refs/tags", "--format=%(refname)%00%(contents)%01").split("\x01")):
        if rx.search(tag):
            print(f"tag {tag.split(chr(0))[0]}")
            hits += 1
    # Positions only, never the matched text: the list stays private.
    print(f"{len(files)} files checked, {hits} match(es)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
