"""Kaggle setup helpers: build llama.cpp, download the GGUF model, start the servers.

Every step raises an error with the relevant log lines when it fails, so a
notebook run stops at the first real problem instead of failing later with
"connection refused".
"""

import glob
import os
import shutil
import subprocess
import sys
import time

LLAMA_TAG = "b13070"
SRC = "/tmp/llama.cpp"
BIN_DIR = "/kaggle/working/llama-bin"
BIN = f"{BIN_DIR}/llama-server"


def _run(cmd, log_path, cwd=None, env=None):
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = open(log_path).read()[-4000:]
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n--- last lines of {log_path} ---\n{tail}")


def gpu_report():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    nvcc = shutil.which("nvcc") or ""
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1] if nvcc else "nvcc not found"
    print(out)
    print("nvcc:", nvcc, "|", ver)
    import re
    drv = re.findall(r"(\d+)\.\d+", out.split(",")[-1]) if out else []
    rel = re.findall(r"release (\d+)", ver)
    if drv and rel and int(rel[0]) >= 13 and int(drv[0]) < 580:
        print(f"WARNING: CUDA {rel[0]} toolkit with driver {drv[0]}: CUDA 13 needs driver 580 or newer, "
              f"so a CUDA 13 build will not run. Use a CUDA 12 toolkit if one is installed under /usr/local.")
    print("cmake:", subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout.splitlines()[0])
    return out


def _find_nvcc():
    for p in [shutil.which("nvcc")] + sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True):
        if p and os.path.exists(p):
            return p
    raise RuntimeError("nvcc not found: select 'GPU T4 x2' in the notebook settings.")


def find_libcuda():
    """Path of the CUDA driver library (libcuda). CMake's FindCUDAToolkit only finds an
    unversioned libcuda.so or a stub; Kaggle's CUDA 13 image has neither, only libcuda.so.1."""
    pats = ["/usr/lib/x86_64-linux-gnu/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so", "/usr/local/nvidia/lib64/libcuda.so.1",
            "/usr/lib64/libcuda.so", "/usr/lib64/libcuda.so.1",
            "/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so"]
    pats += sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so.*")) + sorted(glob.glob("/usr/local/cuda*/lib64/stubs/libcuda.so"))
    try:  # ask the dynamic loader as a last resort
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
        pats += [l.split("=>")[-1].strip() for l in out.splitlines() if "libcuda.so" in l]
    except Exception:
        pass
    for p in pats:
        if os.path.exists(p):
            return p
    return None


def cmake_cuda_flags():
    lib = find_libcuda()
    if lib:
        print("CUDA driver library:", lib)
        return [f"-DCUDA_cuda_driver_LIBRARY={lib}"]
    print("No libcuda found: building with GGML_CUDA_NO_VMM=ON (does not link the driver library).")
    return ["-DGGML_CUDA_NO_VMM=ON"]


def extra_include_flags(nvcc):
    """llama.cpp includes <nvml.h>. If the toolkit lacks it, fetch NVIDIA's nvidia-nvml-dev wheel
    (headers only) for the same CUDA major version and add it to the include path."""
    inc = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))), "include")
    if os.path.exists(os.path.join(inc, "nvml.h")):
        return []
    import re
    import zipfile
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    major = re.findall(r"release (\d+)", ver)[0]
    d = "/tmp/nvml_whl"
    os.makedirs(d, exist_ok=True)
    _run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", d, f"nvidia-nvml-dev=={major}.*"], "/tmp/nvml.log")
    extra = "/tmp/extra_include"
    os.makedirs(extra, exist_ok=True)
    for w in glob.glob(f"{d}/*.whl"):
        for n in zipfile.ZipFile(w).namelist():
            if n.endswith("/nvml.h"):
                open(f"{extra}/nvml.h", "wb").write(zipfile.ZipFile(w).read(n))
    if not os.path.exists(f"{extra}/nvml.h"):
        raise RuntimeError("nvml.h not found in the toolkit or in nvidia-nvml-dev")
    print("Added nvml.h from nvidia-nvml-dev", major)
    return [f"-DCMAKE_CUDA_FLAGS=-I{extra}", f"-DCMAKE_CXX_FLAGS=-I{extra}", f"-DCMAKE_C_FLAGS=-I{extra}"]


def build_llama_server(jobs=4):
    """Build llama-server with CUDA for the T4 (compute capability 7.5). About 12-15 minutes."""
    if os.path.exists(BIN):
        return BIN
    cached = glob.glob("/kaggle/input/**/llama-bin/llama-server", recursive=True)
    if cached:
        shutil.copytree(os.path.dirname(cached[0]), BIN_DIR, dirs_exist_ok=True)
        for f in glob.glob(f"{BIN_DIR}/*"):
            os.chmod(f, 0o755)
        if _works(BIN):
            print("Using cached llama-bin from", os.path.dirname(cached[0]))
            return BIN
    # A partial clone from an interrupted earlier run breaks "git clone": remove it.
    if os.path.exists(SRC) and not os.path.exists(f"{SRC}/CMakeLists.txt"):
        shutil.rmtree(SRC)
    if not os.path.exists(SRC):
        _run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
              "https://github.com/ggml-org/llama.cpp", SRC], "/tmp/clone.log")
    shutil.rmtree(f"{SRC}/build", ignore_errors=True)  # never reuse a failed configure
    nvcc = _find_nvcc()
    env = dict(os.environ, CUDACXX=nvcc, PATH=os.path.dirname(nvcc) + ":" + os.environ["PATH"])
    _run(["cmake", "-B", "build", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
          f"-DCMAKE_CUDA_COMPILER={nvcc}", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF",
          "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release",
          "-DGGML_CCACHE=OFF"] + cmake_cuda_flags() + extra_include_flags(nvcc),
         "/tmp/cmake.log", cwd=SRC, env=env)
    t = time.time()
    print("Compiling llama-server with CUDA (about 15-25 minutes on Kaggle's 4 CPU cores) ...", flush=True)
    _run(["cmake", "--build", "build", "--config", "Release", f"-j{jobs}", "--target", "llama-server"],
         "/tmp/build.log", cwd=SRC, env=env)
    print(f"built in {(time.time() - t) / 60:.1f} min")
    os.makedirs(BIN_DIR, exist_ok=True)
    for f in glob.glob(f"{SRC}/build/bin/*"):
        if os.path.isfile(f):
            shutil.copy(f, BIN_DIR)
    if not _works(BIN):
        raise RuntimeError("llama-server was built but does not start; see the output above.")
    return BIN


def _works(binary):
    env = dict(os.environ, LD_LIBRARY_PATH=f"{BIN_DIR}:" + os.environ.get("LD_LIBRARY_PATH", ""))
    p = subprocess.run([binary, "--version"], capture_output=True, text=True, env=env)
    print((p.stdout + p.stderr).strip()[-400:])
    return p.returncode == 0


def download_model(model_dir="/tmp/models", repo="Qwen/Qwen3-8B-GGUF", filename="Qwen3-8B-Q8_0.gguf"):
    from huggingface_hub import hf_hub_download
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        path = hf_hub_download(repo, filename, local_dir=model_dir)
    print(path, f"{os.path.getsize(path) / 1e9:.2f} GB")
    return path


def start_servers(gguf, ports=(8080, 8081), ctx=24576, parallel=3, timeout_s=600):
    """One llama-server per GPU. Returns the processes; raises with the log if a server fails."""
    import requests
    if not os.path.exists(BIN):
        raise RuntimeError(f"{BIN} does not exist: section 2 (build) failed or was skipped. Fix that error first.")
    if not os.path.exists(gguf):
        raise RuntimeError(f"model file {gguf} does not exist: run section 3 first.")
    procs = []
    env_base = dict(os.environ, LD_LIBRARY_PATH=f"{BIN_DIR}:" + os.environ.get("LD_LIBRARY_PATH", ""))
    for gpu, port in enumerate(ports):
        log = open(f"/tmp/llama_{port}.log", "w")
        env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen(
            [BIN, "-m", gguf, "-ngl", "99", "-c", str(ctx), "--parallel", str(parallel), "--jinja",
             "--host", "127.0.0.1", "--port", str(port), "--alias", "qwen3-8b"],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True))
    t0 = time.time()
    for p, port in zip(procs, ports):
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"llama-server on port {port} exited:\n" + open(f"/tmp/llama_{port}.log").read()[-4000:])
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                    print(port, "ready")
                    break
            except Exception:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"llama-server on port {port} not ready after {timeout_s}s:\n"
                                   + open(f"/tmp/llama_{port}.log").read()[-4000:])
            time.sleep(3)
    os.environ["LT_ENDPOINTS"] = ",".join(f"http://127.0.0.1:{p}/v1" for p in ports)
    return procs


def speed_check(port=8080):
    import requests
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=300, json={
        "model": "qwen3-8b", "max_tokens": 300,
        "messages": [{"role": "user", "content": "Write 150 words about memory in AI agents."}],
        "chat_template_kwargs": {"enable_thinking": False}}).json()
    n = r["usage"]["completion_tokens"]
    print(f"{n / (time.time() - t):.1f} tokens/s (single stream)")
    print(r["choices"][0]["message"]["content"][:300])
