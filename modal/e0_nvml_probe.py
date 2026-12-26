"""E0 gate: can a Modal GPU container read NVML power and the energy counter?

Run:  modal run e0_nvml_probe.py
Prints one JSON line per GPU type. Costs a few cents.
"""

import json

import modal

app = modal.App("pie-energy-e0-nvml-probe")
image = modal.Image.debian_slim(python_version="3.12").pip_install("nvidia-ml-py")


def _probe(label: str) -> dict:
    import time

    import pynvml as n

    n.nvmlInit()
    h = n.nvmlDeviceGetHandleByIndex(0)
    out = {"label": label, "name": n.nvmlDeviceGetName(h), "driver": n.nvmlSystemGetDriverVersion()}

    def tryget(key, fn):
        try:
            out[key] = fn()
        except n.NVMLError as e:  # record what the sandbox refuses
            out[key] = f"ERR {e}"

    tryget("power_limit_w", lambda: n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000)
    tryget("power_w", lambda: n.nvmlDeviceGetPowerUsage(h) / 1000)
    tryget("sm_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM))
    tryget("temp_c", lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU))
    tryget("energy_mj_t0", lambda: n.nvmlDeviceGetTotalEnergyConsumption(h))
    t0 = time.monotonic()
    time.sleep(10)
    dt = time.monotonic() - t0
    tryget("energy_mj_t1", lambda: n.nvmlDeviceGetTotalEnergyConsumption(h))
    if isinstance(out.get("energy_mj_t0"), int) and isinstance(out.get("energy_mj_t1"), int):
        out["idle_w_from_counter"] = round((out["energy_mj_t1"] - out["energy_mj_t0"]) / 1000 / dt, 2)
    n.nvmlShutdown()
    return out


@app.function(image=image, gpu="L4", timeout=300)
def probe_l4() -> dict:
    return _probe("L4")


@app.function(image=image, gpu="H100", timeout=300)
def probe_h100() -> dict:
    return _probe("H100")


@app.local_entrypoint()
def main():
    for r in (probe_l4.remote(), probe_h100.remote()):
        print(json.dumps(r))
