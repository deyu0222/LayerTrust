"""Kaggle wrapper around gpu_setup (kept so the Kaggle notebook keeps working)."""

import glob
import os
import shutil

from . import gpu_setup as g
from .gpu_setup import download_model, speed_check  # noqa: F401

BIN_DIR = "/kaggle/working/llama-bin"
BIN = f"{BIN_DIR}/llama-server"


def gpu_report():
    return g.report()


def build_llama_server(jobs=4):
    caches = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/llama-*.tar.gz", recursive=True)})
    old = glob.glob("/kaggle/input/**/llama-bin/llama-server", recursive=True)
    if old and not os.path.exists(BIN):
        shutil.copytree(os.path.dirname(old[0]), BIN_DIR, dirs_exist_ok=True)
        for f in glob.glob(f"{BIN_DIR}/*"):
            os.chmod(f, 0o755)
    return g.build_llama_server(BIN_DIR, cache_dirs=["/kaggle/working/build-cache"] + caches, jobs=jobs)


def start_servers(gguf, ports=(8080, 8081), ctx=None, parallel=None, timeout_s=900):
    gl = [x for x in g.gpus() if 8080 + x["index"] in ports]
    procs, _ = g.start_servers(BIN, gguf, gl, timeout_s=timeout_s)
    return procs
