"""E0: build Pie from source with CUDA on Modal, then a smoke run on an L4 that
reads the NVML energy counter around a fixed-length generation load.

Run the cheap NVML probe (e0_nvml_probe.py) first.

  modal run e0_build_and_smoke.py::build   # CPU only
  modal run e0_build_and_smoke.py::smoke   # one L4

build accepts --repo and --ref. Outputs are stored in the Modal Volume "pie-energy".
"""

import json

import modal

PIE_REPO = "https://github.com/pie-project/pie"
PIE_REF = "050ad9545ea7b000f646bf0ed269b690c0ce26ec"  # main on Nov 13, 2026 (#1638)
HOST_TOOLCHAIN = "1.98.1"  # rust-toolchain.toml
WASM_TOOLCHAIN = "nightly-2026-10-18"  # examples/rust-toolchain.toml
INFERLETS = [
    "text-completion",
    "naive-baseline",
    "text-completion-bench",
    "prefix-tree-kv-cache",
    "cacheback-speculative-decoding",
]
MODEL = "Qwen/Qwen3.5-0.8B"  # the model Pie's own CUDA end-to-end script serves
PORT = 18517

app = modal.App("pie-energy-e0")
vol = modal.Volume.from_name("pie-energy", create_if_missing=True)
VOL = "/vol"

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


@app.function(image=image, cpu=32, memory=65536, timeout=3 * 3600, volumes={VOL: vol})
def build(repo: str = PIE_REPO, ref: str = PIE_REF) -> str:
    import shutil
    import time
    from pathlib import Path

    t0 = time.time()
    src = Path("/root/pie")
    sh(f"git clone --filter=blob:none -q {repo} {src} && git -C {src} checkout -q {ref}")
    sh("cargo build --release -p pie --features cuda --bin pie", cwd=str(src))
    pkgs = " ".join(f"-p {p}" for p in INFERLETS)
    sh(f"cargo build -q --release --target wasm32-wasip3 {pkgs}", cwd=str(src / "examples"))

    out = Path(VOL) / "build" / ref[:12]
    if out.exists():
        shutil.rmtree(out)
    (out / "wasm").mkdir(parents=True)
    shutil.copy2(src / "target/release/pie", out / "pie")
    for p in INFERLETS:
        wasm = src / "examples/target/wasm32-wasip3/release" / (p.replace("-", "_") + ".wasm")
        shutil.copy2(wasm, out / "wasm" / wasm.name)
    shutil.copytree(src / "packages/python/client", out / "client")
    (Path(VOL) / "build" / "LATEST").write_text(ref[:12])
    vol.commit()
    return f"built {ref[:12]} in {(time.time() - t0) / 60:.1f} min -> {out}"


class EnergyReader:
    """Reads GPU 0's cumulative energy counter, and samples power, SM clock and
    temperature twice a second in a background thread."""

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

    def close(self):
        self._stop.set()
        self._t.join()
        self.n.nvmlShutdown()


@app.function(image=image, gpu="L4", cpu=4, memory=32768, timeout=3600, volumes={VOL: vol})
def smoke(idle_s: int = 60, load_s: int = 90, max_tokens: int = 256, batch: int = 16) -> dict:
    import asyncio
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    tag = (Path(VOL) / "build" / "LATEST").read_text().strip()
    b = Path(VOL) / "build" / tag
    shutil.copy2(b / "pie", "/usr/local/bin/pie")
    os.chmod("/usr/local/bin/pie", 0o755)
    sh(f"uv pip install --system -q {b / 'client'}")

    home = Path(VOL) / "pie_home"
    home.mkdir(parents=True, exist_ok=True)
    os.environ["PIE_HOME"] = str(home)
    sh(f"pie model import {MODEL}")
    vol.commit()  # keep the imported model for later runs
    (home / "config.toml").write_text(f"""[server]
listen = "127.0.0.1:{PORT}"
[model]
name = "default"
source = "{MODEL}"
device_memory_share = 0.85
[engine]
type = "cuda"
device = ["cuda:0"]
activation_dtype = "bfloat16"
[sandbox]
allow_fs = false
allow_network = false
""")
    sh("pie doctor || true")

    log_path = Path("/root/pie-serve.log")
    log = log_path.open("w")
    serve = subprocess.Popen(["pie", "serve"], stdout=log, stderr=subprocess.STDOUT)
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

        prompts = [f"Write a long story about city number {i}." for i in range(batch)]
        bench_input = {
            "prompts": prompts, "max_tokens": max_tokens, "ignore_eos": True,
            "temperature": 0.0, "return_text": False, "batch_concurrency": batch,
        }

        async def run_once(client, name, given):
            proc = await client.launch_process(name, given)
            return await proc.result()

        async def drive() -> dict:
            async with PieClient(f"ws://127.0.0.1:{PORT}") as client:
                await client.authenticate("ci")
                checks = {
                    "text-completion": str(await run_once(
                        client, "text-completion",
                        {"prompt": "The capital of France is", "max_tokens": 4}))[:120],
                    "naive-baseline": str(await run_once(
                        client, "naive-baseline",
                        {"prompt": "The capital of France is", "max_tokens": 4}))[:120],
                }
                await run_once(client, "text-completion-bench", bench_input)  # warm-up

                er = EnergyReader()
                t0, e0 = time.monotonic(), er.energy_j()
                time.sleep(idle_s)
                t1, e1 = time.monotonic(), er.energy_j()
                runs, sample = 0, None
                while time.monotonic() - t1 < load_s:
                    sample = await run_once(client, "text-completion-bench", bench_input)
                    runs += 1
                t2, e2 = time.monotonic(), er.energy_j()
                er.close()
                tokens = runs * batch * max_tokens
                return {
                    "checks": checks,
                    "bench_result_sample": str(sample)[:300],
                    "idle": {"s": round(t1 - t0, 1), "j": round(e1 - e0, 1),
                             "w": round((e1 - e0) / (t1 - t0), 1), **er.summary(t0, t1)},
                    "load": {"s": round(t2 - t1, 1), "j": round(e2 - e1, 1),
                             "w": round((e2 - e1) / (t2 - t1), 1), "runs": runs,
                             "output_tokens": tokens,
                             "j_per_token": round((e2 - e1) / tokens, 5) if tokens else None,
                             "tokens_per_s": round(tokens / (t2 - t1), 1),
                             **er.summary(t1, t2)},
                }

        result = {"build": tag, "gpu": "L4", "model": MODEL, **asyncio.run(drive())}
    finally:
        serve.terminate()
        serve.wait(timeout=60)
        log.close()
    if "panicked at" in log_path.read_text():
        result["server_panicked"] = True
    out = Path(VOL) / "results" / f"e0_smoke_{tag}_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    vol.commit()
    return result


@app.local_entrypoint()
def main():
    print(build.remote())
    print(json.dumps(smoke.remote(), indent=2))
