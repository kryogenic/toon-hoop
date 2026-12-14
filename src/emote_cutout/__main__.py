"""Module entrypoint supporting `python -m emote_cutout` and zipapp execution."""

from __future__ import annotations

import sys

from emote_cutout.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
