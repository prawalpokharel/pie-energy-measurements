"""E2: energy cost of prefix sharing and speculation inside Pie, on L4 and H100.

Written with an AI coding assistant (Nov 2026). Not affiliated with the Pie
project.

  modal run e2_energy.py::build_variant
  modal run e2_energy.py::check
  modal run --detach e2_energy.py::full

H100 final runs with Qwen3-8B and a third, ~3,000-token root:

  modal run e2_energy.py::import_8b   # CPU only
  modal run e2_energy.py::check_h100
  modal run --detach e2_energy.py::full_h100

To finish a stopped H100 run in another workspace, upload the build to that
workspace's pie-energy Volume and run import_8b there first, then:

  modal run --detach e2_energy.py::resume_h100 --partial ../results/raw/<stopped run>.json

E2a  prefix sharing. energy-prefix-tree (a variant of the shipped
     prefix-tree-kv-cache, see ../inferlets) with share=true against
     share=false, on roots of about 180 and 1,000 tokens (plus about 3,000
     on the H100).
E2b  speculation. cacheback-speculative-decoding at draft_length 4 against
     draft_length 0 (its own sequential greedy control) and against
     text-completion-bench at temperature 0 (the run-ahead greedy path), on a
     copy workload (high overlap) and a story workload (low overlap).
     max_tokens stays at 120: at 128 or more cacheback switches to a forced
     acceptance benchmark mode that is not lossless.

Each cell is one arm at one concurrency (1 or 16 processes in flight). Each
cell measures 60 s of server idle, then repeats whole work units until at least
60 s of load has passed. Cells run in three rounds, with the order reversed in
the middle round. Results go to the Volume after every cell.
"""

import json

import modal

PIE_REPO = "https://github.com/pie-project/pie"
PIE_REF = "050ad9545ea7b000f646bf0ed269b690c0ce26ec"
TAG = PIE_REF[:12]
HOST_TOOLCHAIN = "1.98.1"
WASM_TOOLCHAIN = "nightly-2026-10-18"
MODEL = "Qwen/Qwen3.5-0.8B"
PORT = 18517

app = modal.App("pie-energy-e2")
vol = modal.Volume.from_name("pie-energy", create_if_missing=True)
VOL = "/vol"

# Same definition as e0_build_and_smoke.py, so Modal reuses the cached image.
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install(
        "build-essential", "pkg-config", "libssl-dev", "git", "curl", "cmake",
        "ninja-build", "jq", "clang", "ca-certificates",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
        " | sh -s -- -y --profile minimal --default-toolchain none",
        f"/root/.cargo/bin/rustup toolchain install {HOST_TOOLCHAIN} --profile minimal",
        f"/root/.cargo/bin/rustup toolchain install {WASM_TOOLCHAIN} --profile minimal"
        " --target wasm32-wasip3",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin"
                ":/usr/sbin:/usr/bin:/sbin:/bin",
        "CARGO_INCREMENTAL": "0",
    })
    .pip_install("nvidia-ml-py", "uv")
)


def sh(cmd: str, cwd: str | None = None) -> None:
    import subprocess

    print(f"$ {cmd}", flush=True)
    subprocess.run(["bash", "-lc", cmd], cwd=cwd, check=True)


# ---------------------------------------------------------------- variant build

@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={VOL: vol})
def build_variant_remote(files: dict[str, str], ref: str = PIE_REF) -> str:
    import shutil
    import time
    from pathlib import Path

    t0 = time.time()
    src = Path("/root/pie")
    sh(f"git clone --filter=blob:none -q {PIE_REPO} {src} && git -C {src} checkout -q {ref}")
    crate = src / "examples" / "energy-prefix-tree"
    for rel, text in files.items():
        p = crate / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    shutil.copy2(src / "examples" / "Cargo.lock", crate / "Cargo.lock")
    sh("cargo build --release --target wasm32-wasip3", cwd=str(crate))
    wasm = crate / "target/wasm32-wasip3/release/energy_prefix_tree.wasm"
    out = Path(VOL) / "build" / ref[:12] / "wasm" / wasm.name
    shutil.copy2(wasm, out)
    vol.commit()
    return f"built {wasm.name} ({wasm.stat().st_size} bytes) in {(time.time() - t0) / 60:.1f} min -> {out}"


@app.local_entrypoint()
def build_variant():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "inferlets" / "energy-prefix-tree"
    files = {str(p.relative_to(root)): p.read_text() for p in root.rglob("*")
             if p.is_file() and p.name != ".DS_Store"}
    print(sorted(files))
    print(build_variant_remote.remote(files))


# ---------------------------------------------------------------- energy reader

class EnergyReader:
    """GPU 0's cumulative energy counter, plus power, SM clock and temperature
    sampled twice a second in a background thread."""

    def __init__(self):
        import threading

        import pynvml as n

        self.n = n
        n.nvmlInit()
        self.h = n.nvmlDeviceGetHandleByIndex(0)
        self.samples: list[tuple[float, float, int, int]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        import time

        n, h = self.n, self.h
        while not self._stop.is_set():
            self.samples.append((
                time.monotonic(),
                n.nvmlDeviceGetPowerUsage(h) / 1000,
                n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
                n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
            ))
            self._stop.wait(0.5)

    def energy_j(self) -> float:
        return self.n.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000

    def summary(self, t_start: float, t_end: float) -> dict:
        s = [x for x in self.samples if t_start <= x[0] <= t_end]
        if not s:
            return {}
        return {
            "polled_mean_w": round(sum(x[1] for x in s) / len(s), 1),
            "sm_clock_mhz_min_max": [min(x[2] for x in s), max(x[2] for x in s)],
            "temp_c_max": max(x[3] for x in s),
        }

    def per_minute_w(self, t_start: float, t_end: float) -> list[float]:
        out, t = [], t_start
        while t < t_end:
            s = [x[1] for x in self.samples if t <= x[0] < min(t + 60, t_end)]
            if s:
                out.append(round(sum(s) / len(s), 1))
            t += 60
        return out

    def close(self):
        self._stop.set()
        self._t.join()
        self.n.nvmlShutdown()


# ---------------------------------------------------------------- workloads

WORDS = (
    "river stone market winter garden letter window harbor engine signal paper "
    "orange silver morning village teacher doctor student bridge forest mountain "
    "budget meeting report project server station kitchen library museum ticket "
    "season weather traffic network battery machine pattern number history "
    "careful quiet bright narrow ancient simple modern heavy gentle sudden "
    "carry follow answer gather measure repair travel listen explain describe "
    "between under across before after during without toward against beyond "
    "council farmer sailor painter driver baker nurse pilot clerk miner "
    "lantern blanket compass ladder bucket candle mirror pocket basket hammer"
).split()

STORY_TOPICS = [
    "a lighthouse keeper who finds a map", "two rival bakers in a small town",
    "a robot that learns to garden", "a train that never stops",
    "a child who befriends a storm", "a musician who loses her hearing",
    "a city where nobody sleeps", "a detective afraid of the dark",
    "an old ship's last voyage", "a library that rearranges itself",
    "a farmer and a stubborn goat", "a painter who paints the future",
    "a pilot lost over the desert", "a clockmaker's strange apprentice",
    "a village under a frozen lake", "a postman delivering letters to the moon",
]

SYSTEM = "Continue the requested text."  # cacheback's own system text


def passage(seed: int, n_chars: int) -> str:
    import random

    rng = random.Random(seed)
    out, size = [], 0
    while size < n_chars:
        k = rng.randint(8, 16)
        s = " ".join(rng.choice(WORDS) for _ in range(k))
        s = s[0].upper() + s[1:] + "."
        out.append(s)
        size += len(s) + 1
    return " ".join(out)


def copy_prompt(i: int) -> str:
    return ("Copy the passage below exactly, word for word, two times.\n\nPassage:\n"
            + passage(1000 + i, 600))


def story_prompt(i: int) -> str:
    return f"Write a short original story about {STORY_TOPICS[i % len(STORY_TOPICS)]}."


TREE_BRANCHES = [
    " A first reader asks for a summary of the report above.",
    " A second reader asks for the open risks in the report above.",
]
TREE_LEAVES = [" Answer in one paragraph:", " Answer as a short list:"]
ROOT_CHARS = {"short": 1100, "long": 6600, "xl": 19800}


def tree_input(i: int, size: str, share: bool, num_tokens: int) -> dict:
    return {
        "root": f"Report {i}. " + passage(2000 + i, ROOT_CHARS[size]),
        "branches": TREE_BRANCHES, "leaves": TREE_LEAVES,
        "num_tokens": num_tokens, "share": share, "ignore_eos": True,
    }


def spec_request(arm: str, prompt: str, max_tokens: int) -> tuple[str, dict]:
    if arm == "bench":
        return "text-completion-bench", {
            "prompt": prompt, "system": SYSTEM, "no_think": True, "temperature": 0.0,
            "max_tokens": max_tokens, "ignore_eos": True, "return_text": False,
        }
    k = {"cb0": 0, "cb4": 4}[arm]
    return "cacheback-speculative-decoding", {
        "prompt": prompt, "max_tokens": max_tokens, "draft_length": k, "ignore_eos": True,
    }


def out_tokens(res: dict) -> list[int]:
    if "leaves" in res:
        return [t for leaf in res["leaves"] for t in leaf["tokens"]]
    return list(res.get("token_ids") or res.get("tokens") or [])


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------- the run

def _run(mode: str, gpu_label: str = "L4", model: str = MODEL,
         roots: tuple[str, ...] = ("short", "long"), todo: list | None = None) -> dict:
    import asyncio
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    full = mode in ("full", "resume")
    idle_s = 60 if full else 10
    load_s = 60 if full else 10
    rounds = 3 if full else 1
    bare_idle_s = 60 if full else 15
    long_idle_s = 300 if full else 20
    n_prompts = 16
    spec_tokens = 120
    tree_tokens = 32

    b = Path(VOL) / "build" / TAG
    shutil.copy2(b / "pie", "/usr/local/bin/pie")
    os.chmod("/usr/local/bin/pie", 0o755)
    sh(f"uv pip install --system -q {b / 'client'}")
    home = Path(VOL) / "pie_home"
    os.environ["PIE_HOME"] = str(home)
    if not any((home / "artifacts").glob(model.replace("/", "--") + "/*.zt")):
        sh(f"pie model import {model}")
        vol.commit()
    (home / "config.toml").write_text(f"""[server]
listen = "127.0.0.1:{PORT}"
[model]
name = "default"
source = "{model}"
device_memory_share = 0.85
[engine]
type = "cuda"
device = ["cuda:0"]
activation_dtype = "bfloat16"
[sandbox]
allow_fs = false
allow_network = false
""")

    ts = int(time.time())
    out_path = Path(VOL) / "results" / f"e2_{mode}_{gpu_label}_{TAG}_{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"mode": mode, "build": TAG, "gpu": gpu_label, "model": model,
                    "settings": {"idle_s": idle_s, "load_s": load_s, "rounds": rounds,
                                 "spec_max_tokens": spec_tokens, "tree_num_tokens": tree_tokens,
                                 "n_prompts": n_prompts, "roots": list(roots),
                                 "root_chars": {r: ROOT_CHARS[r] for r in roots}},
                    "cells": [], "errors": []}

    def save():
        out_path.write_text(json.dumps(result, indent=1))
        vol.commit()

    def log(msg: str):
        print(f"[e2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    er = EnergyReader()
    import pynvml as n
    result["gpu_name"] = n.nvmlDeviceGetName(er.h)
    result["driver"] = n.nvmlSystemGetDriverVersion()

    # Bare idle: GPU attached, no Pie process.
    t0, e0 = time.monotonic(), er.energy_j()
    time.sleep(bare_idle_s)
    t1, e1 = time.monotonic(), er.energy_j()
    result["bare_idle"] = {"s": round(t1 - t0, 1), "w": round((e1 - e0) / (t1 - t0), 2),
                           **er.summary(t0, t1)}
    log(f"bare idle {result['bare_idle']}")

    log_path = Path("/root/pie-serve.log")
    slog = log_path.open("w")
    serve = subprocess.Popen(["pie", "serve"], stdout=slog, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            text = log_path.read_text()
            if "Server ready" in text or "✗" in text:
                break
            time.sleep(2)
        if "Server ready" not in log_path.read_text():
            raise RuntimeError("server did not come up:\n" + log_path.read_text()[-3000:])
        for w in sorted((b / "wasm").glob("*.wasm")):
            sh(f"pie inferlet install {w}")

        from pie_client import PieClient

        copy_ps = [copy_prompt(i) for i in range(n_prompts)]
        story_ps = [story_prompt(i) for i in range(n_prompts)]
        spec_prompts = {"copy": copy_ps, "story": story_ps}

        async def launch(client, name, given) -> dict:
            proc = await client.launch_process(name, given)
            return await proc.result()

        def unit_requests(exp, workload, arm, conc, k):
            """The k-th work unit of a cell: `conc` requests to run at once."""
            reqs = []
            for j in range(conc):
                i = (k * conc + j) % n_prompts
                if exp == "E2a":
                    reqs.append(("energy-prefix-tree",
                                 tree_input(i, workload, arm == "share", tree_tokens)))
                else:
                    reqs.append(spec_request(arm, spec_prompts[workload][i], spec_tokens))
            return reqs

        async def drive() -> None:
            async with PieClient(f"ws://127.0.0.1:{PORT}") as client:
                await client.authenticate("ci")

                # Correctness and warm-up, one request at a time.
                checks: dict = {}
                n_check = n_prompts if mode == "full" else 4
                for workload in ("copy", "story"):
                    rows = []
                    for i in range(n_check):
                        got, again = {}, {}
                        for arm in ("bench", "cb0", "cb4"):
                            name, given = spec_request(arm, spec_prompts[workload][i], spec_tokens)
                            got[arm] = await launch(client, name, given)
                        # The same arms again, to tell run-to-run nondeterminism
                        # apart from differences between computation paths.
                        for arm in ("bench", "cb0", "cb4"):
                            name, given = spec_request(arm, spec_prompts[workload][i], spec_tokens)
                            again[arm] = await launch(client, name, given)
                        tb, t0_, t4 = (out_tokens(got[a]) for a in ("bench", "cb0", "cb4"))
                        rows.append({
                            "repeat_eq": {a: out_tokens(got[a]) == out_tokens(again[a])
                                          for a in ("bench", "cb0", "cb4")},
                            "cb0_vs_cb4_diverge_at": None if t0_ == t4 else common_prefix(t0_, t4),
                            "prompt_tokens_bench": got["bench"].get("num_prompt_tokens"),
                            "prompt_tokens_cb": got["cb0"].get("prompt_tokens"),
                            "len": [len(tb), len(t0_), len(t4)],
                            "cb0_eq_cb4": t0_ == t4,
                            "bench_eq_cb0": tb == t0_,
                            "prefix_bench_cb0": common_prefix(tb, t0_),
                            "prefix_cb0_cb4": common_prefix(t0_, t4),
                            "cb4_acceptance": got["cb4"].get("acceptance_rate"),
                            "cb4_verification_steps": got["cb4"].get("verification_steps"),
                        })
                    checks[f"E2b_{workload}"] = rows
                    log(f"check E2b {workload}: repeat-identical "
                        f"{ {a: sum(r['repeat_eq'][a] for r in rows) for a in ('bench', 'cb0', 'cb4')} }, "
                        f"cb0==cb4 {sum(r['cb0_eq_cb4'] for r in rows)}/{len(rows)}, "
                        f"bench==cb0 {sum(r['bench_eq_cb0'] for r in rows)}/{len(rows)}, "
                        f"acc {[r['cb4_acceptance'] for r in rows][:4]}")
                for size in roots:
                    rows = []
                    for i in range(min(n_check, 4)):
                        a = await launch(client, "energy-prefix-tree", tree_input(i, size, True, tree_tokens))
                        c = await launch(client, "energy-prefix-tree", tree_input(i, size, False, tree_tokens))
                        rows.append({
                            "root_tokens": a["root_tokens"],
                            "prefill_share": a["prefill_tokens"], "prefill_noshare": c["prefill_tokens"],
                            "output_tokens": [a["output_tokens"], c["output_tokens"]],
                            "leaves_equal": out_tokens(a) == out_tokens(c),
                            "leaf_prefixes": [common_prefix(x["tokens"], y["tokens"])
                                              for x, y in zip(a["leaves"], c["leaves"])],
                        })
                    checks[f"E2a_{size}"] = rows
                    log(f"check E2a {size}: {rows[0]}")
                result["checks"] = checks
                save()

                # Long server idle, to see whether idle power settles.
                t0, e0 = time.monotonic(), er.energy_j()
                await asyncio.sleep(long_idle_s)
                t1, e1 = time.monotonic(), er.energy_j()
                result["server_idle"] = {"s": round(t1 - t0, 1), "w": round((e1 - e0) / (t1 - t0), 2),
                                         "per_minute_polled_w": er.per_minute_w(t0, t1),
                                         **er.summary(t0, t1)}
                log(f"server idle {result['server_idle']}")
                save()

                cells = []
                for size in roots:
                    for conc in (1, 16):
                        for arm in ("noshare", "share"):
                            cells.append(("E2a", size, arm, conc))
                for workload in ("copy", "story"):
                    for conc in (1, 16):
                        for arm in ("bench", "cb0", "cb4"):
                            cells.append(("E2b", workload, arm, conc))
                if not full:  # a quick pass over the riskiest cells
                    big = roots[-1]
                    cells = [
                        ("E2a", big, "noshare", 16), ("E2a", big, "share", 16),
                        ("E2a", "short", "share", 1), ("E2b", "copy", "cb4", 1),
                        ("E2b", "copy", "bench", 16), ("E2b", "copy", "cb0", 16),
                        ("E2b", "copy", "cb4", 16), ("E2b", "story", "cb4", 16),
                    ]

                schedule = [(r, *c) for r in range(rounds)
                            for c in (cells if r % 2 == 0 else list(reversed(cells)))]
                if todo is not None:  # resume: only the listed cells, in schedule order
                    want = {tuple(t) for t in todo}
                    schedule = [s for s in schedule if s in want]
                    result["resumed_cells"] = [list(s) for s in schedule]
                    log(f"resume: {len(schedule)} cells")
                for r, exp, workload, arm, conc in schedule:
                    try:
                        await measure(client, r, exp, workload, arm, conc)
                    except Exception as ex:  # keep going, record what broke
                        result["errors"].append({"round": r, "cell": [exp, workload, arm, conc],
                                                 "error": repr(ex)[:2000]})
                        log(f"ERROR {exp} {workload} {arm} c{conc}: {ex!r}"[:500])
                    save()

        async def measure(client, r, exp, workload, arm, conc):
            ti0, ei0 = time.monotonic(), er.energy_j()
            await asyncio.sleep(idle_s)
            ti1, ei1 = time.monotonic(), er.energy_j()
            idle_w = (ei1 - ei0) / (ti1 - ti0)

            t1, e1 = time.monotonic(), er.energy_j()
            k, n_req, tokens, prefill = 0, 0, 0, 0
            acc, steps, first_unit = [], 0, None
            while True:
                reqs = unit_requests(exp, workload, arm, conc, k)
                res = await asyncio.gather(*(launch(client, nm, g) for nm, g in reqs))
                for x in res:
                    toks = out_tokens(x)
                    tokens += len(toks)
                    prefill += x.get("prefill_tokens", 0)
                    if "acceptance_rate" in x:
                        acc.append(x["acceptance_rate"])
                        steps += x.get("verification_steps", 0)
                if first_unit is None:
                    first_unit = [out_tokens(x) for x in res]
                n_req += len(res)
                k += 1
                if time.monotonic() - t1 >= load_s:
                    break
            t2, e2 = time.monotonic(), er.energy_j()
            dt, de = t2 - t1, e2 - e1
            cell = {
                "round": r, "exp": exp, "workload": workload, "arm": arm, "concurrency": conc,
                "idle": {"s": round(ti1 - ti0, 1), "w": round(idle_w, 2), **er.summary(ti0, ti1)},
                "load": {"s": round(dt, 2), "j": round(de, 1), "w": round(de / dt, 2),
                         "units": k, "requests": n_req, "output_tokens": tokens,
                         "prefill_tokens": prefill,
                         "j_per_token": round(de / tokens, 6) if tokens else None,
                         "net_j_per_token": round((de - idle_w * dt) / tokens, 6) if tokens else None,
                         "j_per_request": round(de / n_req, 4),
                         "net_j_per_request": round((de - idle_w * dt) / n_req, 4),
                         "tokens_per_s": round(tokens / dt, 1), **er.summary(t1, t2)},
                "first_unit_tokens": first_unit,
            }
            if acc:
                cell["load"]["mean_acceptance"] = round(sum(acc) / len(acc), 4)
                cell["load"]["verification_steps"] = steps
            result["cells"].append(cell)
            L = cell["load"]
            log(f"r{r} {exp} {workload:5s} {arm:7s} c{conc:<2d} idle {idle_w:5.1f} W | "
                f"{L['w']:5.1f} W {L['s']:5.1f} s {L['requests']:4d} req {L['tokens_per_s']:7.1f} tok/s "
                f"{L['j_per_token']} J/tok net {L['net_j_per_token']} | clk {L.get('sm_clock_mhz_min_max')}")

        asyncio.run(drive())
    finally:
        serve.terminate()
        try:
            serve.wait(timeout=60)
        except subprocess.TimeoutExpired:
            serve.kill()
        slog.close()
        er.close()
        text = log_path.read_text()
        if "panicked at" in text:
            result["server_panicked"] = True
        result["serve_log_tail"] = text[-4000:]
        save()
    log(f"saved {out_path}")
    return {"path": str(out_path), "errors": result["errors"], "n_cells": len(result["cells"])}


@app.function(image=image, gpu="L4", cpu=4, memory=32768, timeout=1800, volumes={VOL: vol})
def run_check() -> dict:
    return _run("check")


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=4 * 3600, volumes={VOL: vol})
def run_full() -> dict:
    return _run("full")


@app.local_entrypoint()
def check():
    print(json.dumps(run_check.remote(), indent=1))


@app.local_entrypoint()
def full():
    print(json.dumps(run_full.remote(), indent=1))


# ---------------------------------------------------------------- H100 final runs

MODEL_8B = "Qwen/Qwen3-8B"  # Pie catalog: qwen3_dense, bf16 weights, bf16 KV
H100_ROOTS = ("short", "long", "xl")  # about 180, 1,000 and 3,000 root tokens


@app.function(image=image, cpu=4, memory=32768, timeout=3600, volumes={VOL: vol})
def import_model_remote(model: str = MODEL_8B) -> str:
    """Download and convert a model into the Volume's PIE_HOME, on CPU only."""
    import os
    import shutil
    import time
    from pathlib import Path

    t0 = time.time()
    b = Path(VOL) / "build" / TAG
    shutil.copy2(b / "pie", "/usr/local/bin/pie")
    os.chmod("/usr/local/bin/pie", 0o755)
    home = Path(VOL) / "pie_home"
    os.environ["PIE_HOME"] = str(home)
    sh("pie model import --help || true")
    sh(f"pie model import {model}")
    vol.commit()
    arts = sorted(str(p) for p in (home / "artifacts").glob(model.replace("/", "--") + "/*"))
    return f"imported {model} in {(time.time() - t0) / 60:.1f} min: {arts}"


@app.local_entrypoint()
def import_8b():
    print(import_model_remote.remote(MODEL_8B))


# "H100!" stops Modal from serving the request on an H200.
@app.function(image=image, gpu="H100!", cpu=4, memory=49152, timeout=1800, volumes={VOL: vol})
def run_h100_check() -> dict:
    return _run("check", "H100", MODEL_8B, H100_ROOTS)


@app.function(image=image, gpu="H100!", cpu=4, memory=49152, timeout=5 * 3600, volumes={VOL: vol})
def run_h100_full() -> dict:
    return _run("full", "H100", MODEL_8B, H100_ROOTS)


@app.function(image=image, gpu="H100!", cpu=4, memory=49152, timeout=4 * 3600, volumes={VOL: vol})
def run_h100_resume(todo: list) -> dict:
    return _run("resume", "H100", MODEL_8B, H100_ROOTS, todo=todo)


@app.local_entrypoint()
def resume_h100(partial: str):
    """Runs the cells a stopped full H100 run did not reach. `partial` is that
    run's result JSON, downloaded locally."""
    d = json.loads(open(partial).read())
    done = {(c["round"], c["exp"], c["workload"], c["arm"], c["concurrency"]) for c in d["cells"]}
    cells = [("E2a", s, a, c) for s in H100_ROOTS for c in (1, 16) for a in ("noshare", "share")]
    cells += [("E2b", w, a, c) for w in ("copy", "story") for c in (1, 16) for a in ("bench", "cb0", "cb4")]
    todo = [[r, *c] for r in range(3) for c in cells if (r, *c) not in done]
    print(f"{len(done)} cells done, {len(todo)} to run")
    print(json.dumps(run_h100_resume.remote(todo), indent=1))


@app.local_entrypoint()
def check_h100():
    print(json.dumps(run_h100_check.remote(), indent=1))


@app.local_entrypoint()
def full_h100():
    print(json.dumps(run_h100_full.remote(), indent=1))
