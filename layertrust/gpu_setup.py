"""GPU setup for Colab and Kaggle: build llama.cpp with CUDA, download the GGUF model,
start one llama-server per GPU.

Every step raises an error with the relevant log lines when it fails, so a notebook
stops at the first real problem. The built binary can be saved to and restored from a
cache folder (Google Drive on Colab, an input dataset on Kaggle), so the 15-45 minute
build runs only once.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

LLAMA_TAG = "b13070"
SRC = "/tmp/llama.cpp"


def _run(cmd, log_path, cwd=None, env=None):
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = open(log_path).read()[-4000:]
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n--- last lines of {log_path} ---\n{tail}")


# ----------------------------------------------------------------------------- hardware
CC_BY_NAME = {"T4": "75", "L4": "89", "A100": "80", "H100": "90", "A10": "86", "V100": "70", "P100": "60",
              "L40": "89", "A40": "86", "RTX 6000": "89", "P4": "61", "K80": "37"}


def _cc_from_name(name):
    for k, v in CC_BY_NAME.items():
        if k in name:
            return v
    return ""


def _smi(args):
    try:
        p = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", "nvidia-smi not found"
    except subprocess.TimeoutExpired:
        return 124, "", "nvidia-smi timed out"


def gpus():
    """List of dicts: index, name, mem_gb, cc (compute capability as '75', '80', ...).

    Three methods, in order: nvidia-smi with compute_cap; nvidia-smi without compute_cap
    (older drivers) plus a name table; PyTorch. Raises with the raw nvidia-smi output if
    no GPU is found, so the cause is visible."""
    raw = []
    rc, out, err = _smi(["--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"])
    raw.append((rc, out, err))
    res = []
    if rc == 0:
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 4 and f[0].isdigit():
                try:
                    mem = float(f[2]) / 1024
                except ValueError:
                    continue
                cc = f[3].replace(".", "") if f[3][:1].isdigit() else _cc_from_name(f[1])
                res.append({"index": int(f[0]), "name": f[1], "mem_gb": mem, "cc": cc})
    if not res:
        rc, out, err = _smi(["--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
        raw.append((rc, out, err))
        if rc == 0:
            for line in out.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) >= 3 and f[0].isdigit():
                    try:
                        res.append({"index": int(f[0]), "name": f[1], "mem_gb": float(f[2]) / 1024,
                                    "cc": _cc_from_name(f[1])})
                    except ValueError:
                        pass
    if not res:
        try:
            import torch
            for i in range(torch.cuda.device_count()):
                pr = torch.cuda.get_device_properties(i)
                res.append({"index": i, "name": pr.name, "mem_gb": pr.total_memory / 1024 ** 3,
                            "cc": f"{pr.major}{pr.minor}"})
        except Exception as e:
            raw.append(("torch", "", repr(e)))
    for g in res:
        if not g["cc"]:
            raise RuntimeError(f"Unknown compute capability for GPU '{g['name']}'. Pass archs=['75'] (T4) etc.")
    if not res:
        detail = "\n".join(f"[{rc}] stdout: {o.strip()[:300]} | stderr: {e.strip()[:300]}" for rc, o, e in raw)
        raise RuntimeError("No NVIDIA GPU found. In Colab choose Runtime > Change runtime type > T4 GPU "
                           "(or L4 / A100), then Runtime > Restart session and run all cells again.\n" + detail)
    return res


def _find_nvcc():
    for p in [shutil.which("nvcc")] + sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True):
        if p and os.path.exists(p):
            return p
    raise RuntimeError("nvcc not found. Select a GPU runtime.")


def cuda_version(nvcc):
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    m = re.findall(r"release (\d+)\.(\d+)", out)
    return f"{m[0][0]}.{m[0][1]}" if m else "unknown"


def report():
    g = gpus()
    for x in g:
        print(f"GPU {x['index']}: {x['name']}, {x['mem_gb']:.1f} GB, compute capability {x['cc']}")
    d = _smi(["--query-gpu=driver_version", "--format=csv,noheader"])[1].split()
    drv = d[0] if d else "0"
    nvcc = _find_nvcc()
    cv = cuda_version(nvcc)
    print(f"driver {drv} | nvcc {nvcc} (CUDA {cv}) | CPU cores {os.cpu_count()}")
    if cv.split(".")[0] == "13" and drv.split(".")[0].isdigit() and int(drv.split(".")[0]) < 580:
        print("WARNING: CUDA 13 needs driver 580 or newer; a CUDA 13 build will not run on this driver.")
    return g


# ----------------------------------------------------------------------------- build
def find_libcuda():
    """Path of the CUDA driver library. CMake's FindCUDAToolkit only looks for an unversioned
    libcuda.so or a stub; some images (Kaggle CUDA 13) have only libcuda.so.1, and Colab keeps the
    driver libraries in /usr/lib64-nvidia."""
    pats = ["/usr/lib64-nvidia/libcuda.so", "/usr/lib64-nvidia/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so", "/usr/local/nvidia/lib64/libcuda.so.1",
            "/usr/lib64/libcuda.so", "/usr/lib64/libcuda.so.1",
            "/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so"]
    pats += sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so.*"))
    try:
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
    """llama.cpp includes <nvml.h>. If the toolkit lacks it, take it from NVIDIA's nvidia-nvml-dev wheel."""
    inc = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))), "include")
    if os.path.exists(os.path.join(inc, "nvml.h")):
        return []
    import zipfile
    major = cuda_version(nvcc).split(".")[0]
    d = "/tmp/nvml_whl"
    os.makedirs(d, exist_ok=True)
    _run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", d, f"nvidia-nvml-dev=={major}.*"], "/tmp/nvml.log")
    extra = "/tmp/extra_include"
    os.makedirs(extra, exist_ok=True)
    for w in glob.glob(f"{d}/*.whl"):
        z = zipfile.ZipFile(w)
        for n in z.namelist():
            if n.endswith("/nvml.h"):
                open(f"{extra}/nvml.h", "wb").write(z.read(n))
    if not os.path.exists(f"{extra}/nvml.h"):
        raise RuntimeError("nvml.h not found in the toolkit or in nvidia-nvml-dev")
    print("Added nvml.h from nvidia-nvml-dev", major)
    return [f"-DCMAKE_CUDA_FLAGS=-I{extra}", f"-DCMAKE_CXX_FLAGS=-I{extra}", f"-DCMAKE_C_FLAGS=-I{extra}"]


def _lib_env(bin_dir):
    extra = [bin_dir] + [d for d in ("/usr/lib64-nvidia",) if os.path.isdir(d)]
    return dict(os.environ, LD_LIBRARY_PATH=":".join(extra + [os.environ.get("LD_LIBRARY_PATH", "")]))


def _works(binary, bin_dir):
    p = subprocess.run([binary, "--version"], capture_output=True, text=True, env=_lib_env(bin_dir))
    print((p.stdout + p.stderr).strip()[-300:])
    return p.returncode == 0


def build_tag(archs, nvcc):
    return f"llama-{LLAMA_TAG}-cuda{cuda_version(nvcc)}-sm{'_'.join(archs)}"


def build_llama_server(bin_dir, cache_dirs=(), archs=None, jobs=None):
    """Return the path of a working llama-server built for the GPUs of this machine.

    Order: an existing binary in bin_dir -> a cached archive <cache_dir>/<tag>.tar.gz -> a new build.
    A new build is saved to the first cache dir, so it is not repeated in later sessions.
    """
    nvcc = _find_nvcc()
    archs = archs or sorted({g["cc"] for g in gpus()})
    tag = build_tag(archs, nvcc)
    binary = os.path.join(bin_dir, "llama-server")
    if os.path.exists(binary) and _works(binary, bin_dir):
        return binary
    for c in cache_dirs:
        arc = os.path.join(c, f"{tag}.tar.gz")
        if os.path.exists(arc):
            os.makedirs(bin_dir, exist_ok=True)
            with tarfile.open(arc) as t:
                t.extractall(bin_dir)
            if _works(binary, bin_dir):
                print("Using cached build", arc)
                return binary
    if os.path.exists(SRC) and not os.path.exists(f"{SRC}/CMakeLists.txt"):
        shutil.rmtree(SRC)  # partial clone from an interrupted run
    if not os.path.exists(SRC):
        _run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
              "https://github.com/ggml-org/llama.cpp", SRC], "/tmp/clone.log")
    shutil.rmtree(f"{SRC}/build", ignore_errors=True)
    env = dict(os.environ, CUDACXX=nvcc, PATH=os.path.dirname(nvcc) + ":" + os.environ["PATH"])
    _run(["cmake", "-B", "build", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(archs)}",
          f"-DCMAKE_CUDA_COMPILER={nvcc}", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF",
          "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release",
          "-DGGML_CCACHE=OFF"] + cmake_cuda_flags() + extra_include_flags(nvcc),
         "/tmp/cmake.log", cwd=SRC, env=env)
    jobs = jobs or os.cpu_count() or 2
    print(f"Compiling llama-server for sm_{'/'.join(archs)} with {jobs} jobs. This takes about "
          f"{'40-60' if jobs <= 2 else '15-25'} minutes and is done only once.", flush=True)
    t = time.time()
    _run(["cmake", "--build", "build", "--config", "Release", f"-j{jobs}", "--target", "llama-server"],
         "/tmp/build.log", cwd=SRC, env=env)
    print(f"built in {(time.time() - t) / 60:.1f} min")
    os.makedirs(bin_dir, exist_ok=True)
    for f in glob.glob(f"{SRC}/build/bin/*"):
        if os.path.isfile(f):
            shutil.copy(f, bin_dir)
    if not _works(binary, bin_dir):
        raise RuntimeError("llama-server was built but does not start; see the output above.")
    for c in cache_dirs[:1]:
        os.makedirs(c, exist_ok=True)
        arc = os.path.join(c, f"{tag}.tar.gz")
        with tarfile.open(arc + ".part", "w:gz") as t:
            for f in os.listdir(bin_dir):
                t.add(os.path.join(bin_dir, f), arcname=f)
        os.replace(arc + ".part", arc)
        print("Saved build to", arc)
    return binary


# ----------------------------------------------------------------------------- model and servers
def download_model(model_dir="/content/models", repo="Qwen/Qwen3-8B-GGUF", filename="Qwen3-8B-Q8_0.gguf"):
    from huggingface_hub import hf_hub_download
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        path = hf_hub_download(repo, filename, local_dir=model_dir)
    print(path, f"{os.path.getsize(path) / 1e9:.2f} GB")
    return path


def server_config(mem_gb):
    """Context and parallel slots that fit Qwen3-8B Q8_0 (8.7 GB) plus the KV cache."""
    if mem_gb >= 39:
        return {"ctx": 65536, "parallel": 8}
    if mem_gb >= 22:
        return {"ctx": 40960, "parallel": 5}
    return {"ctx": 24576, "parallel": 3}       # 15-16 GB (T4)


def start_servers(binary, gguf, gpu_list=None, base_port=8080, timeout_s=900, log_dir="/tmp"):
    """Start one llama-server per GPU. Returns (processes, total parallel slots)."""
    import requests
    if not os.path.exists(binary):
        raise RuntimeError(f"{binary} does not exist: the build step failed or was skipped.")
    if not os.path.exists(gguf):
        raise RuntimeError(f"model file {gguf} does not exist: run the download step first.")
    gpu_list = gpu_list if gpu_list is not None else gpus()
    bin_dir = os.path.dirname(binary)
    procs, ports, slots = [], [], 0
    for g in gpu_list:
        cfg = server_config(g["mem_gb"])
        port = base_port + g["index"]
        log = open(f"{log_dir}/llama_{port}.log", "w")
        env = dict(_lib_env(bin_dir), CUDA_VISIBLE_DEVICES=str(g["index"]))
        procs.append(subprocess.Popen(
            [binary, "-m", gguf, "-ngl", "99", "-c", str(cfg["ctx"]), "--parallel", str(cfg["parallel"]),
             "--jinja", "--host", "127.0.0.1", "--port", str(port), "--alias", "qwen3-8b"],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True))
        ports.append(port)
        slots += cfg["parallel"]
        print(f"GPU {g['index']} ({g['name']}): port {port}, context {cfg['ctx']}, {cfg['parallel']} slots")
    t0 = time.time()
    for p, port in zip(procs, ports):
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"llama-server on port {port} exited:\n" + open(f"{log_dir}/llama_{port}.log").read()[-4000:])
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                    print(port, "ready")
                    break
            except Exception:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"llama-server on port {port} not ready after {timeout_s}s:\n"
                                   + open(f"{log_dir}/llama_{port}.log").read()[-4000:])
            time.sleep(3)
    os.environ["LT_ENDPOINTS"] = ",".join(f"http://127.0.0.1:{p}/v1" for p in ports)
    return procs, slots


def speed_check(port=8080):
    import requests
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=300, json={
        "model": "qwen3-8b", "max_tokens": 200,
        "messages": [{"role": "user", "content": "Write 100 words about memory in AI agents."}],
        "chat_template_kwargs": {"enable_thinking": False}}).json()
    n = r["usage"]["completion_tokens"]
    print(f"{n / (time.time() - t):.1f} tokens/s (one request)")
    text = r["choices"][0]["message"]["content"]
    if "<think>" in text:
        print("WARNING: the reply contains <think>: thinking is not switched off; check --jinja.")
    print(text[:300])


# ----------------------------------------------------------------------------- vLLM (BF16)
def start_vllm(model="Qwen/Qwen3-8B", served="qwen3-8b", port=8000, max_len=16384, mem_util=0.90,
               log="/tmp/vllm.log", timeout=1800):
    """Start a vLLM OpenAI server with the unquantized BF16 model (GPU with compute capability >= 8.0).
    Installs vllm if it is missing. Returns the process; sets LT_ENDPOINTS."""
    import importlib.util
    import os
    import subprocess
    import sys
    import time
    import requests
    if importlib.util.find_spec("vllm") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model,
           "--served-model-name", served, "--dtype", "bfloat16", "--max-model-len", str(max_len),
           "--gpu-memory-utilization", str(mem_util), "--enable-prefix-caching", "--port", str(port)]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; see {log}:\n" + open(log).read()[-3000:])
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=3).status_code == 200:
                os.environ["LT_ENDPOINTS"] = f"http://127.0.0.1:{port}/v1"
                print(f"vLLM ready after {time.time()-t0:.0f} s: {model} (BF16) as '{served}'")
                return proc
        except Exception:
            pass
        time.sleep(10)
    proc.terminate()
    raise RuntimeError(f"vLLM did not start in {timeout} s; see {log}")
