"""Kaggle Option B runner: stages gga_agent, launches SGLang Qwen3.8, vLLM Nemotron-3.5-Super-VL, or Gemma-4 server on RTX Pro 6000, validates off-rerun, and serves."""
from __future__ import annotations

import base64
import contextlib
import copy
import glob
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START_T = time.time()
WORKING_DIR = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None
_SGLANG_LAUNCH_SPEC: dict[str, object] | None = None
_EXTRA_VLM_SPECS: list[dict[str, object]] = []
# On competition rerun, hand off to GGAInferenceServer inside Kaggle's 15-min startup cap;
# off-rerun benchmarks wait for full model warmup before running holdout + sample suites.
SERVE_DEADLINE_S = (13.5 if RERUN else 38.0) * 60.0

_TOKEN_MAP_SHA = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
_TOKENIZER_SHA = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
_EXPERT_TARGET = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
_DENSE_IGNORE = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"


def _log(msg: str) -> None:
    print(f"[{time.time() - START_T:6.1f}s] {msg}", flush=True)


def _find_first(direct_paths: list[Path], fallback_glob: str, parent_levels: int = 0) -> Path | None:
    """Resolve known mount path first so we avoid crawling huge model directories."""
    for p in direct_paths:
        if p.exists():
            return p.parents[parent_levels] if parent_levels else p
    hits = sorted(INPUT_ROOT.glob(fallback_glob))
    if hits:
        return hits[0].parents[parent_levels] if parent_levels else hits[0]
    return None


def _find_harness_root() -> Path:
    found = _find_first(
        [
            INPUT_ROOT / "competitions/generalist-gaming-agent/gga/protocol.py",
            INPUT_ROOT / "generalist-gaming-agent/gga/protocol.py",
        ],
        "*/*/gga/protocol.py",
        parent_levels=1,
    )
    if found is None:
        hits = sorted(INPUT_ROOT.rglob("gga/protocol.py"))
        found = hits[0].parents[1] if hits else None
    if found is None:
        raise FileNotFoundError("Competition harness gga/protocol.py not found under /kaggle/input")
    return found


def _stage_agent_code() -> None:
    code_root = _find_first(
        [
            INPUT_ROOT / "datasets/cyberwinner/gga-agent-code/gga_agent/agent.py",
            INPUT_ROOT / "gga-agent-code/gga_agent/agent.py",
            INPUT_ROOT / "datasets/cyberwinner/gga-agent-code-b/gga_agent/agent.py",
            INPUT_ROOT / "gga-agent-code-b/gga_agent/agent.py",
        ],
        "*/*/gga_agent/agent.py",
        parent_levels=1,
    )
    if code_root is None:
        hits = sorted({p.parents[1] for p in INPUT_ROOT.rglob("gga_agent/agent.py")})
        code_root = hits[0] if hits else None
    if code_root is None:
        raise FileNotFoundError("Attached gga-agent-code dataset not found under /kaggle/input")

    shutil.copy2(code_root / "agent.py", WORKING_DIR / "agent.py")
    dst_pkg = WORKING_DIR / "gga_agent"
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    shutil.copytree(code_root / "gga_agent", dst_pkg)
    src_solvers = code_root / "sample_solvers"
    dst_solvers = WORKING_DIR / "sample_solvers"
    if dst_solvers.exists():
        shutil.rmtree(dst_solvers)
    if src_solvers.is_dir():
        shutil.copytree(src_solvers, dst_solvers)
    if str(WORKING_DIR) not in sys.path:
        sys.path.insert(0, str(WORKING_DIR))
    _log(f"Staged agent code from {code_root} -> {WORKING_DIR}")


def _check_gpu() -> None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _log(f"GPU: {out.stdout.strip() or out.stderr.strip()}")
    except Exception as exc:
        _log(f"nvidia-smi unavailable: {exc}")


def _find_gemma_dir() -> Path | None:
    return _find_first(
        [
            INPUT_ROOT / "models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2/config.json",
            INPUT_ROOT / "models/google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2/config.json",
            INPUT_ROOT / "models/google/gemma-4/other/gemma-4-12b-it-qat-w4a16-ct/2/config.json",
            INPUT_ROOT / "models/google/gemma-4/Other/gemma-4-12b-it-qat-w4a16-ct/2/config.json",
        ],
        "models/*/*gemma-4*/*/*/*/config.json",
        parent_levels=0,
    )


def _find_gemma_weights_dir() -> Path | None:
    cfg = _find_gemma_dir()
    if cfg is not None:
        return cfg.parent
    hits = sorted(INPUT_ROOT.glob("*/*gemma-4*/*/*/*/config.json"))
    return hits[0].parent if hits else None


def _ensure_compressed_tensors(harness_root: Path) -> None:
    if importlib.util.find_spec("compressed_tensors") is not None:
        return
    wheels_dir = harness_root / "kit" / "wheels"
    if not wheels_dir.is_dir():
        wheels_dir = next((p for p in harness_root.rglob("kit/wheels") if p.is_dir()), wheels_dir)
    if not wheels_dir.is_dir():
        raise FileNotFoundError(f"Offline wheels directory not found under {harness_root}")
    _log(f"Installing compressed-tensors offline from {wheels_dir}...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-index",
            "--find-links",
            str(wheels_dir),
            "compressed-tensors",
        ],
        check=True,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _collect_shard_files(*model_dirs: Path) -> list[Path]:
    """Collect unique weight shards listed in model.safetensors.index.json without duplicate dir reads."""
    files: list[Path] = []
    seen: set[Path] = set()
    for mdir in model_dirs:
        idx_p = mdir / "model.safetensors.index.json"
        if idx_p.is_file():
            try:
                index = json.loads(idx_p.read_text())
                for rel in sorted(set((index.get("weight_map") or {}).values())):
                    fp = (mdir / rel).resolve()
                    if fp.is_file() and fp not in seen:
                        seen.add(fp)
                        files.append(fp)
                continue
            except Exception:
                pass
        if mdir.exists() and mdir not in seen:
            seen.add(mdir)
            files.append(mdir)
    return files


def _precache_paths(*paths: Path, threads: int = 4, chunk_mb: int = 16) -> None:
    """Sequentially warm OS page cache over small wheel/archive inputs without saturating FUSE."""
    t0 = time.time()
    chunk_size = chunk_mb * 1024 * 1024
    chunks: list[tuple[int, str, int]] = []
    total_bytes = 0
    file_count = 0

    for idx, base in enumerate(paths):
        if base.is_file():
            sz = base.stat().st_size
            total_bytes += sz
            file_count += 1
            for off in range(0, max(sz, 1), chunk_size):
                chunks.append((idx, str(base), off))
            continue
        for root, _, files in os.walk(base):
            for fn in sorted(files):
                fp = os.path.join(root, fn)
                if not os.path.isfile(fp):
                    continue
                sz = os.path.getsize(fp)
                total_bytes += sz
                file_count += 1
                for off in range(0, max(sz, 1), chunk_size):
                    chunks.append((idx, fp, off))

    if not chunks:
        return
    chunks.sort()
    local = threading.local()

    def _read_chunk(item: tuple[int, str, int]) -> None:
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = bytearray(chunk_size)
        _, path_s, off = item
        try:
            with open(path_s, "rb") as fh:
                fh.seek(off)
                rem = chunk_size
                while rem > 0:
                    n = fh.readinto(buf)
                    if not n:
                        break
                    rem -= n
        except OSError:
            pass

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        list(pool.map(_read_chunk, chunks))
    _log(f"Precached {file_count} files ({total_bytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s")


def _py_version_ok(exe: str | None, major: int = 3, minor: int = 12, require_header: bool = True) -> bool:
    if not exe or not os.path.isfile(exe):
        return False
    try:
        out = subprocess.run(
            [
                exe,
                "-c",
                "import sys, sysconfig, os; print(sys.version_info[0], sys.version_info[1], "
                "int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))))",
            ],
            text=True,
            capture_output=True,
            timeout=20,
        ).stdout.split()
        return len(out) == 3 and int(out[0]) == major and int(out[1]) == minor and (not require_header or int(out[2]) == 1)
    except Exception:
        return False


def _find_python_dev(major: int, minor: int, require_header: bool = True) -> str | None:
    """Search standard paths for a matching CPython interpreter."""
    tag = f"{major}.{minor}"
    cands = [
        sys.executable,
        shutil.which(f"python{tag}"),
        f"/usr/bin/python{tag}",
        f"/usr/local/bin/python{tag}",
        f"/opt/conda/bin/python{tag}",
        *sorted(glob.glob(f"/opt/conda/envs/*/bin/python{tag}")),
        *sorted(glob.glob(f"/root/.local/share/uv/python/cpython-{tag}*/bin/python{tag}")),
        f"/tmp/sgl_py{major}{minor}/python/bin/python{tag}",
    ]
    for exe in cands:
        if _py_version_ok(exe, major, minor, require_header=require_header):
            return str(exe)
    return None


def _find_python312() -> str:
    """Locate or extract CPython 3.12 with headers (needed for Pennyroyal cp312 + Triton/CUDA JIT)."""
    found = _find_python_dev(3, 12, require_header=True)
    if found is not None:
        return found

    dest = Path("/tmp/sgl_py312")
    tars = sorted(INPUT_ROOT.rglob("cpython-3.12*x86_64*linux-gnu*.tar.gz*"))
    dirs = sorted(
        p.parents[1]
        for p in INPUT_ROOT.rglob("python3.12")
        if p.parent.name == "bin" and (p.parents[1] / "include").is_dir()
    )
    if tars:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            tf.extractall(dest, filter="tar") if sys.version_info >= (3, 12) else tf.extractall(dest)
    elif dirs:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(dirs[0], dest / "python", symlinks=True)
    else:
        raise RuntimeError("No CPython 3.12 runtime or standalone tar.gz(.bin) found under /kaggle/input")

    exe_path = dest / "python/bin/python3.12"
    for p in (dest / "python/bin").iterdir():
        with contextlib.suppress(OSError):
            p.chmod(0o755)
    if not _py_version_ok(str(exe_path), 3, 12, require_header=True):
        raise RuntimeError(f"Extracted CPython 3.12 at {exe_path} is incomplete (missing Python.h)")
    return str(exe_path)


def _find_python313() -> str:
    """Locate CPython 3.13 (preferring dev headers) for vLLM 0.34.0 cp313 wheelhouses."""
    for need_hdr in (True, False):
        found = _find_python_dev(3, 13, require_header=need_hdr)
        if found is not None:
            return found
    raise RuntimeError("No CPython 3.13 runtime found on host for vLLM 0.34.0 wheels")


def _extract_uv_bin(uv_whl: Path, prefix: Path) -> Path:
    uv_exe = prefix / "uv"
    with zipfile.ZipFile(uv_whl) as zf:
        members = [n for n in zf.namelist() if Path(n).name == "uv" and not n.endswith("/")]
        if not members:
            raise RuntimeError(f"No uv binary inside {uv_whl}")
        uv_exe.write_bytes(zf.read(members[0]))
    uv_exe.chmod(0o755)
    return uv_exe


def _link_cuda_dir(cuda_home: Path, py_bin: Path, install_env: dict[str, str], *, required: bool = True) -> None:
    libdir = cuda_home / "lib"
    if not libdir.is_dir():
        return
    lib64 = cuda_home / "lib64"
    if not lib64.exists() and not lib64.is_symlink():
        lib64.symlink_to("lib")
    for so in sorted(libdir.glob("*.so.*")):
        lnk = libdir / re.sub(r"\.so\..*$", ".so", so.name)
        if not lnk.exists() and not lnk.is_symlink():
            lnk.symlink_to(so.name)
    if not (libdir / "libcuda.so").exists():
        cands: list[Path] = []
        for d in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
            cands.extend(sorted(p for p in Path(d).glob("libcuda.so*") if p.is_file()))
        if not cands:
            with contextlib.suppress(Exception):
                maps = subprocess.run(
                    [str(py_bin), "-c", 'import torch; torch.cuda.init(); print(open("/proc/self/maps").read())'],
                    env=install_env,
                    text=True,
                    capture_output=True,
                    check=True,
                ).stdout
                cands = [Path(p) for p in re.findall(r"(/[^\s]*libcuda\.so[^\s]*)", maps)]
        if not cands:
            if required:
                raise RuntimeError("libcuda.so not found for CUDA JIT linker")
            return
        lnk = libdir / "libcuda.so"
        if lnk.is_symlink():
            lnk.unlink()
        lnk.symlink_to(cands[0].resolve())


def _set_agent_vlm_env(
    port: int,
    model_name: str,
    *,
    engine: str,
    actor_timeout_s: str = "10.0",
    coach_timeout_s: str = "24.0",
) -> None:
    """Export unified OpenAI VLM server endpoint and Actor/Coach defaults."""
    os.environ["GGA_VLM_ENGINE"] = engine
    os.environ["GGA_VLM_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["GGA_VLM_MODEL"] = model_name
    os.environ["GGA_COACH_MODEL"] = model_name
    os.environ["GGA_DISABLE_THINKING"] = "1"
    os.environ.setdefault("GGA_ACTOR_WAIT_S", "0.52")
    os.environ.setdefault("GGA_ACTOR_MOVING_WAIT_S", "0.33")
    os.environ.setdefault("GGA_ACTOR_MAX_TOKENS", "76")
    os.environ.setdefault("GGA_COACH_MAX_TOKENS", "1000")
    os.environ.setdefault("GGA_COACH_THINK_TOKENS", "950")
    os.environ.setdefault("GGA_COACH_TRIM_TOKENS", "14000")
    os.environ.setdefault("GGA_COACH_KEEP_PAIRS", "2")
    os.environ.setdefault("GGA_COACH_KEEP_PREFIX_THINK", "0")
    os.environ.setdefault("GGA_COACH_STATEFUL", "1")
    os.environ.setdefault("GGA_ENABLE_AUTOPILOT", "1")
    os.environ.setdefault("GGA_CTL_MIN_ELAPSED_S", "3.0")
    os.environ.setdefault("GGA_COACH_INTERVAL_S", "15.0")
    os.environ.setdefault("GGA_COACH_CTL_INTERVAL_S", "6.0")
    os.environ.setdefault("GGA_COACH_MIN_GAP_S", "6.0")
    os.environ.setdefault("GGA_ACTOR_TIMEOUT_S", actor_timeout_s)
    os.environ.setdefault("GGA_COACH_TIMEOUT_S", coach_timeout_s)


def _prepare_draft_view(target_dir: Path, draft_dir: Path, work_root: Path) -> Path | None:
    """Create lightweight symlink view rewriting compressed-tensors MTP target/ignore rules."""
    configs = [draft_dir / "config.json"] if (draft_dir / "config.json").is_file() else sorted(draft_dir.rglob("config.json"))
    selected: tuple[Path, dict] | None = None
    for cfg_path in configs:
        cfg = json.loads(cfg_path.read_text())
        q = cfg.get("quantization_config", {})
        if q.get("quant_method") == "compressed-tensors" and "mtp_routed_experts" in q.get("config_groups", {}):
            selected = (cfg_path.parent, copy.deepcopy(cfg))
            break
    if selected is None:
        return None
    source, cfg = selected
    idx_path = source / "model.safetensors.index.json"
    if not idx_path.is_file():
        return None
    index = json.loads(idx_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    if not any(k.startswith("mtp.layers.0.mlp.experts.") for k in index["weight_map"]):
        return None

    q = cfg["quantization_config"]
    q["config_groups"]["mtp_routed_experts"]["targets"] = [_EXPERT_TARGET]
    q["ignore"] = [_DENSE_IGNORE]
    ident = json.dumps({"src": str(source.resolve()), "tgt": str(target_dir.resolve()), "cfg": cfg}, sort_keys=True)
    view = work_root / f"draft-view-{hashlib.sha256(ident.encode()).hexdigest()[:16]}"
    view.mkdir(parents=True, exist_ok=True)
    (view / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    links: dict[str, Path] = {name: source / name for name in shards}
    links["model.safetensors.index.json"] = idx_path
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"):
        if (target_dir / fn).is_file():
            links[fn] = target_dir / fn
    for rel, src_p in links.items():
        dst_p = view / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if not dst_p.exists() and not dst_p.is_symlink():
            dst_p.symlink_to(src_p)
    return view


def _maybe_start_sglang_pennyroyal() -> tuple[subprocess.Popen | None, Path | None]:
    """Launch SGLang Pennyroyal with Qwen3.8-Flash-Next + optional MTP drafter when attached."""
    wheelhouse_dir = _find_first(
        [INPUT_ROOT / "datasets/dfranzen/pennyroyal-v253/requirements.lock", INPUT_ROOT / "pennyroyal-v253/requirements.lock"],
        "*/*pennyroyal*/requirements.lock",
        parent_levels=0,
    )
    if wheelhouse_dir is not None:
        wheelhouse_dir = wheelhouse_dir.parent
    flash_cfg = _find_first(
        [
            INPUT_ROOT / "models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/transformers/default/1/model.safetensors.index.json",
            INPUT_ROOT / "models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/Transformers/default/1/model.safetensors.index.json",
            INPUT_ROOT / "models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1/model.safetensors.index.json",
            INPUT_ROOT / "models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1/model.safetensors.index.json",
        ],
        "*/*flash-next-w4a16*/*/*/*/model.safetensors.index.json",
        parent_levels=0,
    )
    if wheelhouse_dir is None or flash_cfg is None:
        return None, None

    flash_dir = flash_cfg.parent
    draft_cfg = _find_first(
        [
            INPUT_ROOT / "models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1/model.safetensors.index.json",
            INPUT_ROOT / "models/dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1/model.safetensors.index.json",
        ],
        "*/*flash-next-drafter*/*/*/*/model.safetensors.index.json",
        parent_levels=0,
    )
    draft_dir = draft_cfg.parent if draft_cfg is not None else None
    _log(f"Found SGLang bundle: wheelhouse={wheelhouse_dir} model={flash_dir} draft={draft_dir}")

    prefix = Path("/tmp/sgl-intel")
    prefix.mkdir(parents=True, exist_ok=True)
    venv_dir = prefix / "venv"
    py312_bin = venv_dir / "bin" / "python"
    sglang_bin = venv_dir / "bin" / "sglang"
    wheels_dir = wheelhouse_dir / "wheels"
    lock_file = wheelhouse_dir / "requirements.lock"
    sglang_whls = sorted(wheels_dir.glob("sglang-*.whl"))
    uv_whls = sorted(wheels_dir.glob("uv-*.whl"))
    if not sglang_whls or not uv_whls:
        raise RuntimeError(f"Incomplete Pennyroyal wheelhouse under {wheels_dir}")

    install_env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
    install_env.pop("PYTHONPATH", None)
    marker = prefix / "installed.ok"
    prebuilt = next((p for p in INPUT_ROOT.rglob("sgl-intel-prebuilt.tar*") if p.is_file()), None)
    if prebuilt is not None and not sglang_bin.exists():
        t_ext = time.time()
        _log(f"Extracting prebuilt SGLang + SM120 cache from {prebuilt}")
        if prebuilt.name.endswith(".zst"):
            subprocess.run(["tar", "-I", "zstd", "-xf", str(prebuilt), "-C", str(prefix)], check=True)
        else:
            subprocess.run(["tar", "-xf", str(prebuilt), "-C", str(prefix)], check=True)
        for lc in venv_dir.rglob("libcuda.so"):
            lc.unlink(missing_ok=True)
        marker.write_text("ok\n")
        _log(f"Extracted prebuilt SGLang + SM120 cache in {time.time() - t_ext:.1f}s")
    if not sglang_bin.exists() or not marker.is_file():
        # Warm only the wheelhouse before uv install when prebuilt archive is absent.
        _precache_paths(wheelhouse_dir, threads=4, chunk_mb=16)
        host_py312 = _find_python312()
        uv_exe = _extract_uv_bin(uv_whls[0], prefix)
        if not py312_bin.exists():
            subprocess.run([str(uv_exe), "venv", "--python", host_py312, str(venv_dir)], env=install_env, check=True)
        pip_cmd = [str(uv_exe), "pip", "install", "--python", str(py312_bin), "--no-index", "--find-links", str(wheels_dir)]
        subprocess.run([*pip_cmd, "-r", str(lock_file)], env=install_env, check=True)
        subprocess.run([*pip_cmd, "--reinstall", "--no-deps", str(sglang_whls[0])], env=install_env, check=True)
        marker.write_text("ok\n")
        _log("Installed Pennyroyal SGLang environment in /tmp/sgl-intel/venv")

    cu13 = sorted(venv_dir.glob("lib/python*/site-packages/nvidia/cu13"))
    if not cu13 or not (cu13[0] / "bin/nvcc").is_file():
        raise RuntimeError("Bundled CUDA 13 nvcc missing from Pennyroyal venv")
    cuda_home = cu13[0]
    _link_cuda_dir(cuda_home, py312_bin, install_env, required=True)

    cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
    if not cxx:
        raise RuntimeError("Host C++ compiler not found")
    cc = cxx.replace("g++", "gcc")

    cache_root = prefix / "cache"
    for sub in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "sglang/jit"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    srv_env = dict(os.environ)
    srv_env.pop("PYTHONPATH", None)
    srv_env.update(
        {
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "UV_OFFLINE": "1",
            "UV_PYTHON_DOWNLOADS": "never",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_HOME": str(cuda_home),
            "CUDACXX": str(cuda_home / "bin/nvcc"),
            "PATH": f"{cuda_home / 'bin'}:{venv_dir / 'bin'}:{srv_env.get('PATH', '')}",
            "LD_LIBRARY_PATH": f"{cuda_home / 'lib64'}:{cuda_home / 'lib'}:{srv_env.get('LD_LIBRARY_PATH', '')}",
            "CC": cc,
            "CXX": cxx,
            "CUDAHOSTCXX": cxx,
            "TORCH_CUDA_ARCH_LIST": "12.0",
            "HF_HOME": str(cache_root / "huggingface"),
            "XDG_CACHE_HOME": str(cache_root),
            "TORCH_HOME": str(cache_root / "torch"),
            "CUDA_CACHE_PATH": str(cache_root / "cuda"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
            "TRITON_CACHE_DIR": str(cache_root / "triton"),
            "FLASHINFER_WORKSPACE_BASE": str(cache_root / "flashinfer"),
            "SGLANG_CACHE_DIR": str(cache_root / "sglang"),
            "SGLANG_JIT_CACHE_DIR": str(cache_root / "sglang/jit"),
            "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
            "TOKENIZERS_PARALLELISM": "false",
            "MAX_JOBS": "8",
            "CMAKE_BUILD_PARALLEL_LEVEL": "8",
            "FLASHINFER_NINJA_JOBS": "8",
            "FLASHINFER_NVCC_THREADS": "2",
            "TORCHINDUCTOR_COMPILE_THREADS": "8",
            "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM": "1",
            "SGLANG_SM120_ONLINE_MXFP8": "0",
            "SGLANG_SM120_LOWM_FP8_WEIGHT": "0",
            "SGLANG_SM120_LM_HEAD_FP8": "0",
            "SGLANG_MAMBA_CONV_DTYPE": "bfloat16",
            "SGLANG_NUMA_BIND_V2": "false",
            "SGLANG_MM_PREPROCESS_DEVICE": "cpu",
            "NUMPY_MADVISE_HUGEPAGE": "0",
        }
    )

    port = 8001
    model_name = "flashnext"
    draft_view = _prepare_draft_view(flash_dir, draft_dir, prefix) if draft_dir is not None else None

    max_reqs = max(2, int(os.environ.get("GGA_MAX_RUNNING_REQS", "2") or 2))
    cuda_bs = [str(i) for i in range(1, max_reqs + 1)]
    cmd = [
        str(sglang_bin),
        "serve",
        "--model-path",
        str(flash_dir),
        "--load-format",
        "safetensors",
        "--model-loader-extra-config",
        '{"enable_multithread_load":false}',
        "--served-model-name",
        model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--quantization",
        "auto-round",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mem-fraction-static",
        "0.94",
        "--context-length",
        "65536",
        "--page-size",
        "64",
        "--max-running-requests",
        str(max_reqs),
        "--chunked-prefill-size",
        "8192",
        "--max-prefill-tokens",
        "16384",
        "--cuda-graph-max-bs-decode",
        str(max_reqs),
        "--cuda-graph-bs-decode",
        *cuda_bs,
        "--mamba-ssm-dtype",
        "bfloat16",
        "--max-mamba-cache-size",
        "16",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--mamba-track-interval",
        "64",
        "--mamba-backend",
        "flashinfer",
        "--linear-attn-decode-backend",
        "flashinfer",
        "--linear-attn-prefill-backend",
        "flashinfer",
        "--moe-runner-backend",
        "auto",
        "--ple-offload-embedding",
        "--trust-remote-code",
        "--mm-feature-transport",
        "cpu",
        "--image-processor-backend",
        "pil",
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--default-chat-template-kwargs",
        '{"preserve_thinking":true}',
        "--watchdog-timeout",
        "1800",
        "--schedule-policy",
        "lpm",
        "--warmups",
        "structured_output",
        "--weight-loader-prefetch-checkpoints",
        "--weight-loader-drop-cache-after-load",
        "--gdn-mtp-cache-mode",
        "none",
        "--enable-cache-report",
        "--enable-request-time-stats-logging",
    ]
    tmpl = flash_dir / "chat_template.jinja"
    if tmpl.is_file():
        cmd += ["--chat-template", str(tmpl)]
    if draft_view is not None:
        cmd += [
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--speculative-draft-model-path",
            str(draft_view),
            "--speculative-draft-model-quantization",
            "compressed-tensors",
            "--speculative-moe-runner-backend",
            "auto",
            "--speculative-draft-kv-cache-dtype",
            "fp8_e4m3",
            "--speculative-accept-threshold-single",
            "1.0",
            "--speculative-accept-threshold-acc",
            "1.0",
        ]
        tok_map = wheelhouse_dir / "hot_tokens_64k.pt"
        if tok_map.is_file() and (flash_dir / "tokenizer.json").is_file():
            if _sha256(tok_map) == _TOKEN_MAP_SHA and _sha256(flash_dir / "tokenizer.json") == _TOKENIZER_SHA:
                cmd += ["--speculative-token-map", str(tok_map)]

    if os.environ.get("GGA_SGLANG_PRECACHE_WEIGHTS", "1") == "1":
        warm_dirs = [flash_dir] + ([draft_view] if draft_view is not None else [])
        paths_to_warm = _collect_shard_files(*warm_dirs)
        if paths_to_warm:
            threading.Thread(
                target=_precache_paths,
                args=tuple(paths_to_warm),
                kwargs={"threads": 12, "chunk_mb": 32},
                daemon=True,
            ).start()

    global _SGLANG_LAUNCH_SPEC
    log_path = WORKING_DIR / "sglang_serve.log"
    log_fh = log_path.open("w")
    _SGLANG_LAUNCH_SPEC = {"cmd": cmd, "env": srv_env, "log_path": log_path}
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORKING_DIR),
        env=srv_env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _set_agent_vlm_env(port, model_name, engine="sglang", actor_timeout_s="10.0", coach_timeout_s="24.0")
    os.environ.setdefault("GGA_ACTOR_IMG_SIDE", "800")
    os.environ.setdefault("GGA_ACTOR_FRAMES", "2")
    os.environ.setdefault("GGA_COACH_IMG_SIDE", "1024")
    os.environ.setdefault("GGA_COACH_TURN0_THINK", "800")
    os.environ.setdefault("GGA_PROBE_OPEN_STEP_S", "0.5")
    _log(f"Launched SGLang Pennyroyal PID={proc.pid} (draft={draft_view is not None}) -> {log_path}")
    return proc, log_path


def _ensure_vllm_env() -> tuple[Path, Path, dict[str, str]] | None:
    """Install offline vLLM 0.34.0 wheelhouse once (when attached) and return (wheelhouse, vllm_bin, srv_env)."""
    wheelhouse_lock = _find_first(
        [
            INPUT_ROOT / "datasets/debmalya84/vllm-0-34-0-wheels-py313/requirements.lock",
            INPUT_ROOT / "debmalya84/vllm-0-34-0-wheels-py313/requirements.lock",
            INPUT_ROOT / "vllm-0-34-0-wheels-py313/requirements.lock",
        ],
        "*/*vllm-0-34-0*/requirements.lock",
        parent_levels=0,
    )
    if wheelhouse_lock is None:
        wheelhouse_lock = _find_first([], "*vllm-0-34-0*/requirements.lock", parent_levels=0)
    if wheelhouse_lock is None:
        return None
    wheelhouse_dir = wheelhouse_lock.parent
    wheels_dir = wheelhouse_dir / "wheels" if (wheelhouse_dir / "wheels").is_dir() else wheelhouse_dir
    vllm_whls = sorted(wheels_dir.glob("vllm-*.whl"))
    uv_whls = sorted(wheels_dir.glob("uv-*.whl"))
    if not vllm_whls or not uv_whls:
        raise RuntimeError(f"Incomplete vLLM 0.34.0 wheelhouse under {wheels_dir}")

    prefix = Path("/tmp/vllm-env")
    prefix.mkdir(parents=True, exist_ok=True)
    venv_dir = prefix / "venv"
    py_bin = venv_dir / "bin" / "python"
    vllm_bin = venv_dir / "bin" / "vllm"
    install_env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
    install_env.pop("PYTHONPATH", None)
    marker = prefix / "installed.ok"
    if not vllm_bin.exists() or not marker.is_file():
        t_inst = time.time()
        _precache_paths(wheels_dir, threads=8, chunk_mb=16)
        host_py313 = _find_python313()
        uv_exe = _extract_uv_bin(uv_whls[0], prefix)
        if not py_bin.exists():
            subprocess.run([str(uv_exe), "venv", "--python", host_py313, str(venv_dir)], env=install_env, check=True)
        pip_cmd = [
            str(uv_exe),
            "pip",
            "install",
            "--python",
            str(py_bin),
            "--offline",
            "--no-index",
            "--no-deps",
            "--find-links",
            str(wheels_dir),
        ]
        all_whls = [str(w) for w in sorted(wheels_dir.glob("*.whl")) if not w.name.startswith("uv-")]
        subprocess.run([*pip_cmd, *all_whls], env=install_env, check=True)
        if not vllm_bin.exists():
            subprocess.run([*pip_cmd, "--reinstall", str(vllm_whls[0])], env=install_env, check=True)
        marker.write_text("ok\n")
        _log(f"Installed vLLM 0.34.0 environment in {time.time() - t_inst:.1f}s -> {venv_dir}")

    nv_lib_dirs = sorted({p for p in venv_dir.glob("lib/python*/site-packages/nvidia/*/lib") if p.is_dir()})
    nvcc_cands = sorted(p for p in venv_dir.glob("lib/python*/site-packages/nvidia/*/bin/nvcc") if p.is_file())
    cuda_home = nvcc_cands[0].parents[1] if nvcc_cands else None
    if cuda_home is not None:
        _link_cuda_dir(cuda_home, py_bin, install_env, required=False)

    cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
    cache_root = prefix / "cache"
    for sub in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "vllm"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    srv_env = dict(os.environ)
    srv_env.pop("PYTHONPATH", None)
    extra_bins = ([str(cuda_home / "bin")] if cuda_home is not None else []) + [str(venv_dir / "bin")]
    extra_libs = (
        [str(cuda_home / "lib64"), str(cuda_home / "lib")] if cuda_home is not None else []
    ) + [str(p) for p in nv_lib_dirs]
    srv_env.update(
        {
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "UV_OFFLINE": "1",
            "UV_PYTHON_DOWNLOADS": "never",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PATH": ":".join([*extra_bins, srv_env.get("PATH", "")]),
            "LD_LIBRARY_PATH": ":".join([*extra_libs, srv_env.get("LD_LIBRARY_PATH", "")]),
            "TORCH_CUDA_ARCH_LIST": "12.0",
            "HF_HOME": str(cache_root / "huggingface"),
            "XDG_CACHE_HOME": str(cache_root),
            "TORCH_HOME": str(cache_root / "torch"),
            "CUDA_CACHE_PATH": str(cache_root / "cuda"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
            "TRITON_CACHE_DIR": str(cache_root / "triton"),
            "FLASHINFER_WORKSPACE_BASE": str(cache_root / "flashinfer"),
            "VLLM_CACHE_ROOT": str(cache_root / "vllm"),
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
            "TOKENIZERS_PARALLELISM": "false",
            "MAX_JOBS": "8",
            "CMAKE_BUILD_PARALLEL_LEVEL": "8",
            "FLASHINFER_NINJA_JOBS": "8",
            "TORCHINDUCTOR_COMPILE_THREADS": "8",
        }
    )
    if cuda_home is not None:
        srv_env["CUDA_HOME"] = str(cuda_home)
        srv_env["CUDACXX"] = str(cuda_home / "bin/nvcc")
    if cxx is not None:
        srv_env["CC"] = cxx.replace("g++", "gcc")
        srv_env["CXX"] = cxx
        srv_env["CUDAHOSTCXX"] = cxx
    return wheelhouse_dir, vllm_bin, srv_env


def _spawn_vllm_server(cmd: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_fh = log_path.open("w")
    return subprocess.Popen(
        cmd,
        cwd=str(WORKING_DIR),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _wait_http_models(proc: subprocess.Popen, url: str, log_p: Path | None, deadline: float, label: str) -> bool:
    while time.time() < deadline:
        if proc.poll() is not None:
            _log(f"WARNING: {label} exited early with code {proc.returncode}")
            if log_p and log_p.is_file():
                print(log_p.read_text(errors="replace")[-4000:], flush=True)
            return False
        try:
            with urllib.request.urlopen(url + "/models", timeout=1.5) as resp:
                if resp.status == 200:
                    if log_p and log_p.is_file():
                        _log(f"{log_p.name} summary:\n" + log_p.read_text(errors="replace")[-1200:].strip())
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def _maybe_start_vllm_dual() -> tuple[subprocess.Popen | None, Path | None]:
    """Launch dual-model System 1 (Qwen3.5-4B @ 8001) + System 2 (Qwen3.8-27B-FP8 @ 8002) via vLLM 0.34.0."""
    actor_idx = _find_first(
        [
            INPUT_ROOT / "models/limamateus/qwen3-5-4b/pytorch/default/1/Qwen3.5-4B/model.safetensors.index.json",
            INPUT_ROOT / "models/limamateus/qwen3-5-4b/PyTorch/default/1/Qwen3.5-4B/model.safetensors.index.json",
            INPUT_ROOT / "models/limamateus/qwen3-5-4b/pytorch/default/1/model.safetensors.index.json",
            INPUT_ROOT / "models/limamateus/qwen3-5-4b/PyTorch/default/1/model.safetensors.index.json",
            INPUT_ROOT / "limamateus/qwen3-5-4b/PyTorch/default/1/Qwen3.5-4B/model.safetensors.index.json",
        ],
        "*/*/*qwen3-5-4b*/*/*/*/*/model.safetensors.index.json",
        parent_levels=0,
    )
    if actor_idx is None:
        actor_idx = _find_first([], "*/*/*qwen3-5-4b*/*/*/*/model.safetensors.index.json", parent_levels=0)
    if actor_idx is None:
        actor_idx = _find_first([], "*qwen3-5-4b*/**/*model.safetensors.index.json", parent_levels=0)

    coach_idx = _find_first(
        [
            INPUT_ROOT / "models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1/model.safetensors.index.json",
            INPUT_ROOT / "models/mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1/model.safetensors.index.json",
            INPUT_ROOT / "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1/model.safetensors.index.json",
            INPUT_ROOT / "models/foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1/model.safetensors.index.json",
        ],
        "*/*/*qwen3-8-27b*/*/*/*/model.safetensors.index.json",
        parent_levels=0,
    )
    if coach_idx is None:
        coach_idx = _find_first([], "*/*qwen3-8-27b*/*/*/*/model.safetensors.index.json", parent_levels=0)

    if actor_idx is None or coach_idx is None:
        return None, None

    env_bundle = _ensure_vllm_env()
    if env_bundle is None:
        return None, None
    wheelhouse_dir, vllm_bin, srv_env = env_bundle
    actor_dir = actor_idx.parent
    coach_dir = coach_idx.parent
    _log(f"Found Dual vLLM bundle: wheelhouse={wheelhouse_dir} actor={actor_dir} coach={coach_dir}")

    actor_port, coach_port = 8001, 8002
    actor_model, coach_model = "actor", "coach"
    actor_cmd = [
        str(vllm_bin),
        "serve",
        str(actor_dir),
        "--served-model-name",
        actor_model,
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(actor_port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.24",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "4096",
        "--max-cudagraph-capture-size",
        "8",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--limit-mm-per-prompt",
        '{"image":4,"video":0,"audio":0}',
        "--reasoning-parser",
        "qwen3",
    ]
    coach_cmd = [
        str(vllm_bin),
        "serve",
        str(coach_dir),
        "--served-model-name",
        coach_model,
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(coach_port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.60",
        "--max-model-len",
        "65536",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "8192",
        "--max-cudagraph-capture-size",
        "8",
        "--kv-cache-dtype",
        "fp8",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--limit-mm-per-prompt",
        '{"image":8,"video":0,"audio":0}',
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-auto-tool-choice",
    ]

    if os.environ.get("GGA_VLLM_PRECACHE_WEIGHTS", "1") == "1":
        _precache_paths(*_collect_shard_files(actor_dir), threads=8, chunk_mb=16)

    global _SGLANG_LAUNCH_SPEC
    actor_log = WORKING_DIR / "vllm_actor.log"
    _SGLANG_LAUNCH_SPEC = {"cmd": actor_cmd, "env": srv_env, "log_path": actor_log}
    actor_proc = _spawn_vllm_server(actor_cmd, srv_env, actor_log)
    _log(f"Launched Dual Actor (Qwen3.5-4B) PID={actor_proc.pid} -> {actor_log}")

    # Stagger Coach startup until Actor reserves its CUDA pool cleanly so VRAM profiling cannot collide.
    actor_deadline = min(time.time() + 240.0, START_T + SERVE_DEADLINE_S)
    _wait_http_models(actor_proc, f"http://127.0.0.1:{actor_port}/v1", actor_log, actor_deadline, "Dual Actor")

    if os.environ.get("GGA_VLLM_PRECACHE_WEIGHTS", "1") == "1":
        coach_shards = _collect_shard_files(coach_dir)
        if coach_shards:
            threading.Thread(
                target=_precache_paths,
                args=tuple(coach_shards),
                kwargs={"threads": 12, "chunk_mb": 32},
                daemon=True,
            ).start()

    coach_log = WORKING_DIR / "vllm_coach.log"
    coach_proc = _spawn_vllm_server(coach_cmd, srv_env, coach_log)
    _EXTRA_VLM_SPECS.clear()
    _EXTRA_VLM_SPECS.append(
        {
            "name": "Dual Coach",
            "cmd": coach_cmd,
            "env": srv_env,
            "log_path": coach_log,
            "url": f"http://127.0.0.1:{coach_port}/v1",
            "model": coach_model,
            "proc": coach_proc,
        }
    )

    _set_agent_vlm_env(actor_port, actor_model, engine="vllm", actor_timeout_s="8.0", coach_timeout_s="36.0")
    os.environ["GGA_COACH_URL"] = f"http://127.0.0.1:{coach_port}/v1"
    os.environ["GGA_COACH_MODEL"] = coach_model
    os.environ["GGA_ACTOR_IMG_SIDE"] = "640"
    os.environ["GGA_ACTOR_FRAMES"] = "2"
    os.environ["GGA_ACTOR_MAX_TOKENS"] = "40"
    os.environ["GGA_ACTOR_WAIT_S"] = "0.35"
    os.environ["GGA_ACTOR_MOVING_WAIT_S"] = "0.22"
    os.environ["GGA_COACH_THINK_TOKENS"] = "300"
    os.environ["GGA_COACH_MAX_TOKENS"] = "450"
    os.environ["GGA_COACH_INTERVAL_S"] = "12.0"
    os.environ["GGA_COACH_MIN_GAP_S"] = "5.0"
    _log(f"Launched Dual Coach (Qwen3.8-27B-FP8) PID={coach_proc.pid} -> {coach_log}")
    return actor_proc, actor_log


def _maybe_start_vllm_nemotron() -> tuple[subprocess.Popen | None, Path | None]:
    """Launch offline vLLM 0.34.0 serving Nemotron-3.5-Super-VL-120B-A12B-NVFP4 when attached."""
    nemotron_idx = _find_first(
        [
            INPUT_ROOT / "models/hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/transformers/original/1/model.safetensors.index.json",
            INPUT_ROOT / "models/hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/Transformers/original/1/model.safetensors.index.json",
            INPUT_ROOT / "hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/transformers/original/1/model.safetensors.index.json",
            INPUT_ROOT / "hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/Transformers/original/1/model.safetensors.index.json",
            INPUT_ROOT / "nemotron-3-5-super-vl-120b-a12b-nvfp4/transformers/original/1/model.safetensors.index.json",
            INPUT_ROOT / "nemotron-3-5-super-vl-120b-a12b-nvfp4/Transformers/original/1/model.safetensors.index.json",
        ],
        "*/*/*nemotron-3-5*/*/*/*/model.safetensors.index.json",
        parent_levels=0,
    )
    if nemotron_idx is None:
        nemotron_idx = _find_first([], "*/*nemotron-3-5*/*/*/*/model.safetensors.index.json", parent_levels=0)
    if nemotron_idx is None:
        nemotron_idx = _find_first([], "*nemotron-3-5*/*/*/*/model.safetensors.index.json", parent_levels=0)
    if nemotron_idx is None:
        return None, None

    env_bundle = _ensure_vllm_env()
    if env_bundle is None:
        return None, None
    wheelhouse_dir, vllm_bin, srv_env = env_bundle
    model_dir = nemotron_idx.parent
    _log(f"Found Nemotron vLLM bundle: wheelhouse={wheelhouse_dir} model={model_dir}")

    port = 8001
    model_name = "nemotron-3.5-super-vl"
    cmd = [
        str(vllm_bin),
        "serve",
        str(model_dir),
        "--served-model-name",
        model_name,
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "65536",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "8192",
        "--max-cudagraph-capture-size",
        "16",
        "--kv-cache-dtype",
        "fp8",
        "--block-size",
        "64",
        "--prefix-match-unit",
        "64",
        "--enable-prefix-caching",
        "--mamba-backend",
        "triton",
        "--mamba-ssm-cache-dtype",
        "float16",
        "--enable-mamba-shared-prefix-checkpoint",
        "--async-scheduling",
        "--limit-mm-per-prompt",
        '{"image":8,"video":0,"audio":0}',
        "--reasoning-parser",
        "nemotron_v3",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-auto-tool-choice",
        "--default-chat-template-kwargs",
        '{"truncate_history_thinking":false}',
    ]

    if os.environ.get("GGA_VLLM_PRECACHE_WEIGHTS", "1") == "1":
        paths_to_warm = _collect_shard_files(model_dir)
        if paths_to_warm:
            threading.Thread(
                target=_precache_paths,
                args=tuple(paths_to_warm),
                kwargs={"threads": 12, "chunk_mb": 32},
                daemon=True,
            ).start()

    global _SGLANG_LAUNCH_SPEC
    log_path = WORKING_DIR / "vllm_serve.log"
    _SGLANG_LAUNCH_SPEC = {"cmd": cmd, "env": srv_env, "log_path": log_path}
    proc = _spawn_vllm_server(cmd, srv_env, log_path)
    _set_agent_vlm_env(port, model_name, engine="vllm", actor_timeout_s="12.0", coach_timeout_s="30.0")
    _log(f"Launched vLLM 0.34.0 Nemotron PID={proc.pid} -> {log_path}")
    return proc, log_path


def _maybe_start_gemma_server(harness_root: Path) -> tuple[subprocess.Popen | None, Path | None]:
    weights_dir = _find_gemma_weights_dir()
    if weights_dir is None:
        _log("Gemma-4 weights not attached under /kaggle/input; running System 0+1 only.")
        return None, None

    _ensure_compressed_tensors(harness_root)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    port = 8001
    model_name = "gemma4"
    actor_tokens = os.environ.get("GGA_GEMMA_ACTOR_SOFT_TOKENS", "280")
    coach_tokens = os.environ.get("GGA_GEMMA_COACH_SOFT_TOKENS", "140")

    srv_env = dict(os.environ)
    existing_pp = srv_env.get("PYTHONPATH", "")
    srv_env["PYTHONPATH"] = f"{WORKING_DIR}:{existing_pp}" if existing_pp else str(WORKING_DIR)

    cmd = [
        sys.executable,
        "-m",
        "gga_agent.gemma_server",
        "--weights",
        str(weights_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-name",
        model_name,
        "--actor-soft-tokens",
        str(actor_tokens),
        "--coach-soft-tokens",
        str(coach_tokens),
    ]
    log_path = WORKING_DIR / "gemma_serve.log"
    log_fh = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORKING_DIR),
        env=srv_env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    os.environ["GGA_VLM_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["GGA_VLM_MODEL"] = model_name
    os.environ["GGA_COACH_MODEL"] = model_name
    os.environ["GGA_DISABLE_THINKING"] = "1"
    os.environ.setdefault("GGA_ACTOR_TIMEOUT_S", "8.0")
    os.environ.setdefault("GGA_COACH_TIMEOUT_S", "18.0")
    os.environ.setdefault("GGA_COACH_INTERVAL_S", "28.0")
    os.environ.setdefault("GGA_COACH_MIN_GAP_S", "12.0")
    if "31b" in str(weights_dir).lower():
        os.environ.setdefault("GGA_ACTOR_MOVING_WAIT_S", "0.09")
    _log(f"Launched gemma_server PID={proc.pid} from {weights_dir}")
    return proc, log_path


def _warmup_vlm(url: str, model: str) -> None:
    from PIL import Image

    def _b64_rect(w: int, h: int, rgb: tuple[int, int, int]) -> str:
        im = Image.new("RGB", (w, h), rgb)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    b64_16_10 = _b64_rect(1024, 640, (40, 44, 52))
    b64_16_9 = _b64_rect(1024, 576, (36, 42, 48))
    b64_act_10 = _b64_rect(800, 500, (40, 44, 52))
    b64_act_9 = _b64_rect(800, 450, (36, 42, 48))
    b64_fast_10 = _b64_rect(640, 400, (40, 44, 52))
    b64_fast_9 = _b64_rect(640, 360, (36, 42, 48))
    is_dual = bool(os.environ.get("GGA_COACH_URL") and os.environ.get("GGA_COACH_URL") != url)
    actor_side = int(os.environ.get("GGA_ACTOR_IMG_SIDE", "0") or 0)
    actor_frames = max(1, min(3, int(os.environ.get("GGA_ACTOR_FRAMES", "1") or 1)))
    # Pre-compile Actor vision + prefill kernels at configured resolution shapes.
    if is_dual:
        shapes = (("fast-16:10", [b64_fast_10, b64_fast_10]), ("fast-16:9", [b64_fast_9, b64_fast_9]))
    elif actor_side == 640:
        shapes = (
            ("fast-16:10", [b64_fast_10] * actor_frames),
            ("fast-16:9", [b64_fast_9] * actor_frames),
            ("16:10", [b64_16_10]),
            ("16:9", [b64_16_9]),
        )
    elif actor_side == 800:
        shapes = (
            ("act-16:10", [b64_act_10] * actor_frames),
            ("act-16:9", [b64_act_9] * actor_frames),
            ("16:10", [b64_16_10]),
            ("16:9", [b64_16_9]),
        )
    elif actor_frames >= 2:
        shapes = (
            ("16:10-f", [b64_16_10] * actor_frames),
            ("16:9-f", [b64_16_9] * actor_frames),
            ("16:10", [b64_16_10]),
            ("16:9", [b64_16_9]),
        )
    else:
        shapes = (("act-16:10", [b64_act_10]), ("act-16:9", [b64_act_9]), ("16:10", [b64_16_10]), ("16:9", [b64_16_9]))
    for tag, imgs in shapes:
        content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs]
        content.append({"type": "text", "text": "Reply: tap Space"})
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Reply with one DSL command line only."},
                {"role": "user", "content": content},
            ],
            "max_tokens": 12,
            "temperature": 0.0,
            "stop": ["\n"],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=60) as resp:
            msg = json.loads(resp.read())["choices"][0]["message"]
            txt = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
        _log(f"Actor HTTP warmup ({tag}) OK in {time.time() - t0:.2f}s -> {txt.strip()[:60]}")

    coach_url = os.environ.get("GGA_COACH_URL") or url
    coach_model = os.environ.get("GGA_COACH_MODEL") or model
    if int(os.environ.get("GGA_COACH_THINK_TOKENS", "0") or 0) > 0:
        if is_dual and _EXTRA_VLM_SPECS and not _wait_http_models(
            _EXTRA_VLM_SPECS[0]["proc"], coach_url, _EXTRA_VLM_SPECS[0]["log_path"], START_T + SERVE_DEADLINE_S, "Dual Coach"  # type: ignore[arg-type]
        ):
            _log("Coach not ready within SERVE_DEADLINE_S; skipping Coach warmup so Actor plays immediately.")
            return
        try:
            t0 = time.time()
            c_imgs = [{"type": "image_url", "image_url": {"url": b64_16_10}} for _ in range(3)]
            c_imgs.append({"type": "text", "text": "Say ok."})
            coach_kw = (
                {"enable_thinking": True, "truncate_history_thinking": False}
                if "nemotron" in coach_model.lower()
                else {"enable_thinking": True, "preserve_thinking": True}
            )
            body = {
                "model": coach_model,
                "messages": [
                    {"role": "system", "content": "Reply with one word."},
                    {"role": "user", "content": c_imgs},
                ],
                "max_tokens": 16,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "chat_template_kwargs": coach_kw,
            }
            req = urllib.request.Request(
                coach_url + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                _ = resp.read()
            _log(f"Coach 3-img thinking warmup OK in {time.time() - t0:.2f}s")
        except Exception as exc:  # noqa: BLE001
            _log(f"Coach thinking warmup skipped ({exc})")


def _wait_for_vlm(proc: subprocess.Popen | None, log_p: Path | None) -> None:
    if proc is None:
        return
    url = os.environ.get("GGA_VLM_URL", "")
    model = os.environ.get("GGA_VLM_MODEL", "gemma4")
    if not url:
        return
    deadline = START_T + SERVE_DEADLINE_S
    if _wait_http_models(proc, url, log_p, deadline, "VLM server"):
        _warmup_vlm(url, model)
        return
    _log(f"WARNING: VLM readiness hit SERVE_DEADLINE_S={SERVE_DEADLINE_S:.0f}s; continuing non-blockingly so server finishes during Game 1")
    if log_p and log_p.is_file():
        print(log_p.read_text(errors="replace")[-2500:], flush=True)


def _ensure_playwright(harness_root: Path) -> None:
    """Install offline Playwright + system Chromium deps once and set headless env."""
    if os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == "/tmp/browsers" and importlib.util.find_spec("playwright"):
        os.environ["GGA_HEADLESS"] = "1"
        return
    kit_root = harness_root / "kit"
    if not (kit_root / "wheels").is_dir():
        kit_root = next((p.parent for p in harness_root.rglob("kit/wheels")), kit_root)
    if (kit_root / "wheels").is_dir():
        dst_browsers = Path("/tmp/browsers")
        if not dst_browsers.exists():
            shutil.copytree(kit_root / "browsers", dst_browsers)
            subprocess.run(f"chmod -R +x {dst_browsers}", shell=True, check=False)
        debs = sorted((kit_root / "debs").glob("*.deb"))
        if debs:
            subprocess.run(["dpkg", "-i", *map(str, debs)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(kit_root / "wheels"), "playwright"],
            check=True,
        )
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(dst_browsers)
    os.environ["GGA_HEADLESS"] = "1"


def _run_off_rerun_holdout_smoke(harness_root: Path) -> None:
    """When not in a competition rerun, evaluate on unseen holdout jam games."""
    holdout_root = _find_first(
        [
            INPUT_ROOT / "datasets/alexchilton/gga-open-jam-games-test-set/tools/extra_games_score.py",
            INPUT_ROOT / "gga-open-jam-games-test-set/tools/extra_games_score.py",
        ],
        "*/*/tools/extra_games_score.py",
        parent_levels=1,
    )
    if holdout_root is None:
        _log("Holdout test set not attached; skipping off-rerun holdout benchmark.")
        return

    _ensure_playwright(harness_root)

    work_holdout = Path("/tmp/gga_holdout_work")
    if work_holdout.exists():
        shutil.rmtree(work_holdout)
    work_holdout.mkdir(parents=True)
    shutil.copytree(holdout_root / "tools", work_holdout / "tools")
    shutil.copytree(holdout_root / "baselines", work_holdout / "baselines")
    (work_holdout / "data").mkdir()
    (work_holdout / "data" / "extra_games").symlink_to(holdout_root / "data" / "extra_games")
    (work_holdout / "data" / "raw").symlink_to(harness_root)

    smoke_games = os.environ.get(
        "GGA_KAGGLE_HOLDOUT_GAMES",
        "roads,lovely_drive,terraform,glitched_15,boing_kat,falling_down,"
        "bridge_the_gap,dive_and_pick,radius_raid,sopwith_back,"
        "far_from_ground_control,pulse,captain_katamov,reverse_ground_battle,"
        "backspace_figadore,cat_out,gauntlet_13c,hyperspace,junojs,"
        "lazer_car,rainbow_dash,starship_toggle,stay_off_the_line,super_section",
    )
    smoke_mins = os.environ.get("GGA_KAGGLE_HOLDOUT_MINUTES", "0.5")
    smoke_jobs = os.environ.get("GGA_KAGGLE_HOLDOUT_JOBS", "1")
    _log(f"Running off-rerun holdout validation (pure generalist): games={smoke_games} minutes={smoke_mins} jobs={smoke_jobs}")
    holdout_env = dict(os.environ, GGA_ENABLE_SAMPLE_SOLVERS="0", GGA_TRACE_STDERR="1")
    res = subprocess.run(
        [
            sys.executable,
            str(work_holdout / "tools" / "extra_games_score.py"),
            "--agent",
            str(WORKING_DIR / "agent.py"),
            "--games",
            smoke_games,
            "--minutes",
            smoke_mins,
            "--jobs",
            smoke_jobs,
            "--tag",
            "kaggle_smoke",
        ],
        cwd=work_holdout,
        env=holdout_env,
        text=True,
        capture_output=True,
    )
    print(res.stdout, flush=True)
    if res.returncode != 0 and res.stderr.strip():
        print(res.stderr[-2000:], flush=True)
    smoke_dir = work_holdout / "logs" / "extra_games" / "runs" / "kaggle_smoke"
    _copy_artifacts(smoke_dir, WORKING_DIR / "holdout_results", skip_exts={".webm"})
    _summarize_holdout_results(WORKING_DIR / "holdout_results")


def _run_off_rerun_sample_smoke(harness_root: Path) -> None:
    """When not in a competition rerun, run the 4 official sample games and log VLM telemetry."""
    if os.environ.get("GGA_ENABLE_SAMPLE_SMOKE", "1") != "1":
        return
    _ensure_playwright(harness_root)
    sample_out = Path("/tmp/gga_sample_run")
    if sample_out.exists():
        shutil.rmtree(sample_out)
    sample_mins = os.environ.get("GGA_KAGGLE_SAMPLE_MINUTES", "0.5")
    _log(f"Running off-rerun sample smoke: games=all minutes={sample_mins}")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{harness_root}:{WORKING_DIR}" + (f":{existing_pp}" if existing_pp else "")
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "gga.runner",
            "--agent",
            str(WORKING_DIR / "agent.py"),
            "--games",
            "all",
            "--minutes",
            sample_mins,
            "--out",
            str(sample_out),
        ],
        cwd=harness_root,
        env=env,
        text=True,
        capture_output=True,
    )
    print(res.stdout[-3000:], flush=True)
    if res.returncode != 0 and res.stderr.strip():
        print(res.stderr[-1500:], flush=True)
    agent_log = sample_out / "agent.log"
    if agent_log.is_file() and agent_log.read_text(errors="replace").strip():
        _log("sample agent.log tail:\n" + agent_log.read_text(errors="replace")[-1200:].strip())
    _copy_artifacts(sample_out, WORKING_DIR / "sample_results", skip_exts={".webm"})
    _summarize_step_telemetry("Kaggle Sample-Game VLM & Cadence Telemetry", sample_out)


def _summarize_holdout_results(holdout_dir: Path) -> None:
    """Print an organized 14g/10g split summary + trace counters and save SUMMARY.txt."""
    if not holdout_dir.is_dir():
        return
    core_14 = {
        "boing_kat", "bridge_the_gap", "captain_katamov", "dive_and_pick", "falling_down",
        "far_from_ground_control", "glitched_15", "lovely_drive", "pulse", "radius_raid",
        "reverse_ground_battle", "roads", "sopwith_back", "terraform",
    }
    extra_10 = {
        "backspace_figadore", "cat_out", "gauntlet_13c", "hyperspace", "junojs",
        "lazer_car", "rainbow_dash", "starship_toggle", "stay_off_the_line", "super_section",
    }
    rows: list[str] = [
        "=== Kaggle Holdout Split & Trace Summary ===",
        f"{'game':24} {'split':5} {'stat':4} {'st':>3} {'score':>6} {'ch':>3} {'ctl':>3} {'rej':>3}  notes",
    ]
    s_all: list[float] = []
    s_14: list[float] = []
    s_10: list[float] = []
    tot_ch = tot_ctl = tot_rej = tot_cm = 0

    for fp in sorted(holdout_dir.glob("*.json")):
        obj = json.loads(fp.read_text())
        gid = str(obj.get("game") or obj.get("game_id") or fp.stem)
        split = "14g" if gid in core_14 else ("10g" if gid in extra_10 else "other")
        sc = float(obj.get("score", 0.0))
        st = obj.get("steps", "-")
        err_p = fp.with_suffix(".err")
        txt = err_p.read_text(errors="replace") if err_p.is_file() else ""
        ch = txt.count(" COACH ")
        ctl = txt.count(" CTL_START ")
        rej = txt.count(" CTL_REJECT ")
        cm = txt.count("mode='coach-menu'")
        m_c = re.search(r"t=([0-9.]+)s COACH ", txt)
        m_w = re.findall(r"MENU on=\d+ worked=('[^']*'|None)", txt)
        note_parts = [f"c@{m_c.group(1)}s" if m_c else "no_coach"]
        if m_w:
            note_parts.append(f"start={m_w[-1]}")
        if cm:
            note_parts.append(f"cm={cm}")
        tot_ch += ch
        tot_ctl += ctl
        tot_rej += rej
        tot_cm += cm
        s_all.append(sc)
        if split == "14g":
            s_14.append(sc)
        elif split == "10g":
            s_10.append(sc)
        rows.append(
            f"{gid:24} {split:5} {str(obj.get('status', '?'))[:4]:4} {str(st):>3} "
            f"{sc:6.3f} {ch:3d} {ctl:3d} {rej:3d}  {' '.join(note_parts)}"
        )

    def _mean(xs: list[float]) -> str:
        if not xs:
            return "n/a"
        return f"{sum(xs) / len(xs):.4f} ({sum(1 for x in xs if x > 0)}/{len(xs)} nz)"

    rows.append("--- Totals ---")
    rows.append(f"  Overall JSON : {_mean(s_all)}")
    if s_14:
        rows.append(f"  Core 14g     : {_mean(s_14)}")
    if s_10:
        rows.append(f"  Extra 10g    : {_mean(s_10)}")
    rows.append(f"  Telemetry    : COACH={tot_ch} | CTL_START={tot_ctl} | CTL_REJECT={tot_rej} | coach-menu={tot_cm}")
    summary = "\n".join(rows)
    print("\n" + summary, flush=True)
    (holdout_dir / "SUMMARY.txt").write_text(summary + "\n")


def _copy_artifacts(src_dir: Path, dst_dir: Path, *, skip_exts: set[str] | None = None) -> None:
    if not src_dir.is_dir():
        return
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    ignore = shutil.ignore_patterns(*(f"*{ext}" for ext in (skip_exts or set())))
    shutil.copytree(src_dir, dst_dir, ignore=ignore)
    _log(f"Copied artifacts to {dst_dir}")


def _summarize_step_telemetry(title: str, run_root: Path) -> None:
    """Print per-game action modes, VLM latencies, diff stats, destructive key checks, and sample DSL."""
    from collections import Counter

    step_files = sorted(run_root.rglob("steps.jsonl"))
    if not step_files:
        return
    print(f"\n=== {title} ===", flush=True)
    for sp in step_files:
        modes: Counter[str] = Counter()
        vlm_lats: list[float] = []
        diffs: list[float] = []
        sample_dsl: list[str] = []
        seen_dsl: set[str] = set()
        bad_keys = 0
        refused = 0
        last_vlm = "-"
        errs: set[str] = set()
        total = 0
        for ln in sp.read_text(errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            total += 1
            if rec.get("ok") is False:
                refused += 1
            params = rec.get("params") or (rec.get("action") or {}).get("params") or {}
            tool = rec.get("tool") or (rec.get("action") or {}).get("tool")
            if tool == "press_key" and isinstance(params, dict) and params.get("key") in ("r", "R", "Escape"):
                bad_keys += 1
            meta = rec.get("meta") or (rec.get("action") or {}).get("meta") or {}
            if isinstance(meta, dict):
                modes[str(meta.get("mode", "?"))] += 1
                if "vlm_lat" in meta:
                    vlm_lats.append(float(meta["vlm_lat"]))
                if "diff" in meta:
                    diffs.append(float(meta["diff"]))
                if "vlm" in meta:
                    last_vlm = str(meta["vlm"])
                if meta.get("vlm_err"):
                    errs.add(str(meta["vlm_err"])[:40])
                dsl_txt = meta.get("dsl")
                if dsl_txt and dsl_txt not in seen_dsl and len(sample_dsl) < 4:
                    seen_dsl.add(dsl_txt)
                    sample_dsl.append(str(dsl_txt))
        vlm_lats.sort()
        p50 = vlm_lats[len(vlm_lats) // 2] if vlm_lats else 0.0
        p95 = vlm_lats[min(len(vlm_lats) - 1, int(0.95 * len(vlm_lats)))] if vlm_lats else 0.0
        mean_diff = (sum(diffs) / len(diffs)) if diffs else 0.0
        ep_path = sp.with_name("episode.json")
        lag1_str = "-"
        if ep_path.is_file():
            try:
                cad = json.loads(ep_path.read_text()).get("cadence_stats") or {}
                rep = max(1, int(cad.get("replies", total or 1)))
                lag1_str = f"{100.0 * int((cad.get('lag') or {}).get('1', 0)) / rep:.1f}%"
            except Exception:
                pass
        if not vlm_lats and len(modes) == 1 and "?" in modes:
            print(
                f"{sp.parent.name:18} steps={total:3d} lag1={lag1_str:>6} solver=sample "
                f"ref={refused} rEsc={bad_keys} errs={sorted(errs)[:2]}",
                flush=True,
            )
            continue
        print(
            f"{sp.parent.name:18} steps={total:3d} lag1={lag1_str:>6} vlm={last_vlm:>7} "
            f"lat={p50:.2f}/{p95:.2f}s diff={mean_diff:.2f} ref={refused} rEsc={bad_keys} "
            f"modes={dict(modes)} errs={sorted(errs)[:2]} dsl={sample_dsl}",
            flush=True,
        )


def _start_sglang_watchdog(
    proc_box: list[subprocess.Popen | None],
    stop_event: threading.Event,
) -> threading.Thread | None:
    """Relaunch SGLang (up to 2x) if it dies unexpectedly during long 32-game reruns."""
    spec = _SGLANG_LAUNCH_SPEC
    if spec is None or proc_box[0] is None:
        return None

    def _watch() -> None:
        relaunches = 0
        while not stop_event.wait(5.0):
            cur = proc_box[0]
            if cur is None or cur.poll() is None:
                continue
            if relaunches >= 2:
                return
            relaunches += 1
            _log(f"WARNING: SGLang exited ({cur.returncode}); relaunching #{relaunches}/2...")
            with contextlib.suppress(Exception):
                os.killpg(cur.pid, signal.SIGKILL)
            time.sleep(5.0)
            try:
                log_p = spec["log_path"]
                fh = log_p.open("a")  # type: ignore[union-attr]
                new_proc = subprocess.Popen(
                    spec["cmd"],  # type: ignore[arg-type]
                    cwd=str(WORKING_DIR),
                    env=spec["env"],  # type: ignore[arg-type]
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                proc_box[0] = new_proc
                _wait_for_vlm(new_proc, log_p if isinstance(log_p, Path) else None)
            except Exception as exc:  # noqa: BLE001
                _log(f"SGLang relaunch #{relaunches} failed: {exc!r}")

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    return th


def main() -> None:
    _log(f"Starting Kaggle runner (RERUN={RERUN}, Python={sys.version.split()[0]})")
    _check_gpu()

    harness_root = _find_harness_root()
    if str(harness_root) not in sys.path:
        sys.path.insert(0, str(harness_root))
    os.environ["GGA_ROOT"] = str(harness_root)
    os.environ.setdefault("GGA_DEFAULT_HOLD_MS", "1400")

    _stage_agent_code()
    srv_proc, srv_log = _maybe_start_vllm_dual()
    if srv_proc is None:
        srv_proc, srv_log = _maybe_start_vllm_nemotron()
    if srv_proc is None:
        srv_proc, srv_log = _maybe_start_sglang_pennyroyal()
    if srv_proc is None:
        srv_proc, srv_log = _maybe_start_gemma_server(harness_root)
    proc_box: list[subprocess.Popen | None] = [srv_proc]
    stop_watch = threading.Event()
    try:
        _wait_for_vlm(srv_proc, srv_log)
        _start_sglang_watchdog(proc_box, stop_watch)

        if not RERUN:
            _run_off_rerun_holdout_smoke(harness_root)
            _run_off_rerun_sample_smoke(harness_root)

        from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

        _log("Starting GGAInferenceServer().run()...")
        GGAInferenceServer().run()
        _log("Done.")
    finally:
        stop_watch.set()
        procs_to_stop: list[subprocess.Popen | None] = [proc_box[0]] + [
            spec.get("proc")  # type: ignore[arg-type]
            for spec in _EXTRA_VLM_SPECS
        ]
        for cur in procs_to_stop:
            if cur is not None and cur.poll() is None:
                _log("Stopping VLM server subprocess...")
                cur.terminate()
                try:
                    cur.wait(timeout=10)
                except Exception:
                    cur.kill()


if __name__ == "__main__":
    main()
