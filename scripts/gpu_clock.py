"""GPU clock recording and the locked-clock check.

Run as a program, this is the sampler: a separate process that writes clock, temperature and power to a CSV at a
fixed interval until it is stopped. A separate process does not share the Python lock with the timed loop.
Times are time.perf_counter() values, which are comparable between processes of one machine.

Locked clocks: the lock is set on Windows by the project owner (nvidia-smi -lgc / -lmc as administrator). NVML has
no call that returns the applied lock. check_lock() therefore records every limit NVML does give, and then
confirms the lock by its effect: under a light and a heavy load, every clock sample must equal the expected value.
Without a lock the two loads run at different, changing clocks.
"""

import atexit
import csv
import signal
import subprocess
import sys
import time

import pynvml as nv

FIELDS = ["t", "gr_mhz", "sm_mhz", "mem_mhz", "temp_c", "power_w", "util_pct", "event_reasons", "read_ms"]
TOLERANCE_MHZ = 15  # one step of the supported clock list


def handle():
    nv.nvmlInit()
    return nv.nvmlDeviceGetHandleByIndex(0)


def sample(h):
    t = time.perf_counter()
    row = {
        "t": t,
        "gr_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
        "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
        "mem_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
        "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
        "util_pct": nv.nvmlDeviceGetUtilizationRates(h).gpu,
        "event_reasons": nv.nvmlDeviceGetCurrentClocksEventReasons(h),
    }
    row["read_ms"] = (time.perf_counter() - t) * 1000
    return row


class Sampler:
    """Starts the sampler process. rows() stops it and returns the samples."""

    def __init__(self, path, interval_ms=100):
        self.path = path
        self.proc = subprocess.Popen([sys.executable, __file__, str(path), str(interval_ms)], stdout=subprocess.PIPE)
        atexit.register(self.proc.kill)  # no sampler is left behind if the measurement crashes
        self.proc.stdout.readline()  # wait until NVML is open

    def rows(self):
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(10)
        with open(self.path) as f:
            return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def limits():
    """Every clock limit NVML returns on this system."""
    h = handle()
    out = {
        "max_gr_mhz": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
        "max_mem_mhz": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM),
        "power_limit_w": nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
        "event_reasons": nv.nvmlDeviceGetCurrentClocksEventReasons(h),
    }
    for name, fn in (
        ("pstate", nv.nvmlDeviceGetPerformanceState),
        ("current_freqs", nv.nvmlDeviceGetCurrentClockFreqs),
        ("p0_min_max_gr_mhz", lambda d: nv.nvmlDeviceGetMinMaxClockOfPState(d, nv.NVML_CLOCK_GRAPHICS, 0)),
        ("app_clock_gr_mhz", lambda d: nv.nvmlDeviceGetApplicationsClock(d, nv.NVML_CLOCK_GRAPHICS)),
    ):
        try:
            v = fn(h)
            out[name] = v.decode() if isinstance(v, bytes) else getattr(v, "str", v)
            if not isinstance(out[name], (str, int, float, tuple, list)):
                out[name] = str(v)
        except nv.NVMLError as e:
            out[name] = f"not available: {e}"
    return out


def _load_samples(h, size, pause, seconds, settle):
    import torch

    x = torch.rand(size, size, device="cuda")
    rows, t0, last = [], time.perf_counter(), 0.0
    while (now := time.perf_counter() - t0) < seconds:
        x @ x
        torch.cuda.synchronize()
        if pause:
            time.sleep(pause)
        if now > settle and now - last > 0.1:
            rows.append(sample(h))
            last = now
    return rows


def check_lock(gr_mhz, mem_mhz=None, seconds=3.0, settle=1.0):
    """Returns (locked, evidence). Uses and frees GPU memory, so call it before any memory reading."""
    import torch

    h = handle()
    evidence = {"expected_gr_mhz": gr_mhz, "expected_mem_mhz": mem_mhz, "limits": limits()}
    locked = True
    for name, size, pause in (("light", 256, 0.005), ("heavy", 6144, 0)):
        rows = _load_samples(h, size, pause, seconds, settle)
        for key, want in (("gr_mhz", gr_mhz), ("mem_mhz", mem_mhz)):
            seen = [r[key] for r in rows]
            evidence[f"{name}_{key}_min_max"] = [min(seen), max(seen)]
            if want is not None and any(abs(v - want) > TOLERANCE_MHZ for v in seen):
                locked = False
    torch.cuda.empty_cache()
    return locked, evidence


def main():
    path, interval = sys.argv[1], float(sys.argv[2]) / 1000
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    h = handle()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        print("ready", flush=True)
        due = time.perf_counter()
        while not stop:
            w.writerow(sample(h))
            f.flush()
            due += interval
            time.sleep(max(0.0, due - time.perf_counter()))


if __name__ == "__main__":
    main()
