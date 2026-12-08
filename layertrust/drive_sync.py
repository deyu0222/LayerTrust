"""Keep the run folders on Google Drive while the experiments write to the fast local disk.

Colab can disconnect at any time. The LLM cache (SQLite) and the result files (JSONL)
are written locally and copied to Drive every few minutes:
  * SQLite files are copied with the SQLite backup API, so the copy is always consistent
  * other files are copied to a temporary name and then renamed (no half-written files)
At the start of a session, restore() copies the Drive versions back, so the run resumes.
"""

import os
import shutil
import sqlite3
import threading
import time


def _copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    if src.endswith(".sqlite"):
        s = sqlite3.connect(src)
        d = sqlite3.connect(tmp)
        with d:
            s.backup(d)
        s.close()
        d.close()
    else:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def sync(local_root, drive_root, subdirs=("cache", "results", "paper/figures")):
    n = 0
    for sd in subdirs:
        src_dir = os.path.join(local_root, sd)
        if not os.path.isdir(src_dir):
            continue
        for dirpath, _, files in os.walk(src_dir):
            for f in files:
                if f.endswith(".part"):
                    continue
                src = os.path.join(dirpath, f)
                dst = os.path.join(drive_root, os.path.relpath(src, local_root))
                if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst) \
                        or os.path.getsize(src) != os.path.getsize(dst):
                    _copy_file(src, dst)
                    n += 1
    return n


def restore(drive_root, local_root, subdirs=("cache", "results")):
    """Copy files from Drive that are missing locally or larger on Drive."""
    n = 0
    for sd in subdirs:
        src_dir = os.path.join(drive_root, sd)
        if not os.path.isdir(src_dir):
            continue
        for dirpath, _, files in os.walk(src_dir):
            for f in files:
                if f.endswith(".part"):
                    continue
                src = os.path.join(dirpath, f)
                dst = os.path.join(local_root, os.path.relpath(src, drive_root))
                if not os.path.exists(dst) or os.path.getsize(src) > os.path.getsize(dst):
                    _copy_file(src, dst)
                    n += 1
    print(f"restored {n} files from {drive_root}")
    return n


class Syncer:
    """Background thread that calls sync() every `every` seconds."""

    def __init__(self, local_root, drive_root, every=300):
        self.local_root, self.drive_root, self.every = local_root, drive_root, every
        self._stop = threading.Event()
        self.last = None
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while not self._stop.wait(self.every):
            self.now()

    def now(self):
        try:
            n = sync(self.local_root, self.drive_root)
            self.last = (time.strftime("%H:%M:%S"), n)
        except Exception as e:  # never stop the experiment because Drive is slow
            self.last = (time.strftime("%H:%M:%S"), f"sync error: {e}")
        return self.last

    def stop(self):
        self._stop.set()
        return self.now()
