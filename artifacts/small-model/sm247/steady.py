"""Rename that waits out a short Windows lock (antivirus, indexer) for up to two minutes. One such lock stopped MIT Small's cooldown between its passes on 2026-12-29."""
import os, time


def move(a, b, wait=120):
    end = time.time() + wait
    while True:
        try: return os.replace(a, b)
        except PermissionError:
            if time.time() > end: raise
            time.sleep(1)
