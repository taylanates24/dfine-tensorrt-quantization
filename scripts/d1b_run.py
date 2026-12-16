"""D1b driver, run from WSL: the same scripts on WSL2 and on native Windows, on the same GPU.

  python scripts/d1b_run.py sync                          copy code, ONNX files, weights and images to Windows
  scripts/gpu_run.sh python scripts/d1b_run.py env        inventory of both environments, results/D1b_env.json
  scripts/gpu_run.sh python scripts/d1b_run.py build      complete 3 builds per configuration and environment
  scripts/gpu_run.sh python scripts/d1b_run.py outputs    raw outputs of every engine on 100 val2017 images
  scripts/gpu_run.sh python scripts/d1b_run.py latency    WSL and Windows measurements in turn

Every GPU step runs under one lock, held from its first to its last command. latency.py, build_trt.py and the modules
they import are copied unchanged. Their hashes are checked before each step, so the repository state that a
WSL row records is also true for the Windows rows, which are copied back into results/ after each run.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import COCO_DIR, DFINE_DIR, RESULTS_DIR, ROOT, now, repo_commit, run
from selection import pick

WIN = Path("/mnt/c/dfine-trt-win/repo")
CMD = r"C:\dfine-trt-win\repo\scripts\d1b_win.cmd"
CODE = ["common.py", "pipeline.py", "latency.py", "gpu_clock.py", "layer_precision.py", "build_trt.py", "selection.py",
        "d1b_env.py", "d1b_outputs.py", "d1b_win.cmd"]
ONNX = {"fp32": "engines/dfine-m_fp32.onnx", "fp16": "engines/dfine-m_fp16_autocast.onnx"}
TF32 = {"fp32": "off", "fp16": "on"}
LOCK_MHZ = 2505
IMAGES = 100
# The D1 builds made at the locked clock count as WSL builds. The 08:15 FP32 build of D1 was made at the default clock,
# so by docs/protocol.md its latency cannot be reported, and it does not count.
D1_BUILDS = {
    "fp32": ["D1_dfine-m_fp32_tf32-off_trt-build_20261216-084215"],
    "fp16": ["D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515"],
}
OUT = RESULTS_DIR / "D1b.jsonl"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha(src) != sha(dst):
        shutil.copyfile(src, dst)
    if sha(src) != sha(dst):
        raise SystemExit(f"copy differs: {dst}")


def sync():
    for f in CODE:
        copy(ROOT / "scripts" / f, WIN / "scripts" / f)
    for f in (*ONNX.values(), "data/weights/dfine_m_coco.pth"):
        copy(ROOT / f, WIN / f)
    # latency.py uses the first 64 sorted files of val2017. The comparison images go to their own folder.
    for f in sorted((COCO_DIR / "val2017").glob("*.jpg"))[:64]:
        copy(f, WIN / "data/coco/val2017" / f.name)
    names = pick("val2017", IMAGES, 0)
    for n in names:
        copy(COCO_DIR / "val2017" / n, WIN / "data/d1b_images" / n)
        copy(COCO_DIR / "val2017" / n, ROOT / "data/d1b_images" / n)
    (RESULTS_DIR / "D1b_images.json").write_text(json.dumps(
        {"split": "val2017", "seed": 0, "n": IMAGES, "method": "selection.pick", "files": names}, indent=1) + "\n")
    dst = WIN / "third_party/D-FINE"
    if not dst.exists():
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(DFINE_DIR), str(dst)], check=True)
    commit = run(["git", "rev-parse", "HEAD"], DFINE_DIR)
    subprocess.run(["git", "-C", str(dst), "checkout", "-q", commit], check=True)
    for f in run(["git", "ls-files"], DFINE_DIR).splitlines():
        if sha(DFINE_DIR / f) != sha(dst / f):
            raise SystemExit(f"D-FINE file differs: {f}")
    print("sync ok, D-FINE", commit)


def check_code():
    bad = [f for f in CODE if sha(ROOT / "scripts" / f) != sha(WIN / "scripts" / f)]
    if bad:
        raise SystemExit(f"Windows copy is out of date, run sync: {bad}")


def python(env, *args):
    """Run a script in one environment, output to this terminal. Returns its exit code."""
    if env == "wsl2":
        return subprocess.run([sys.executable, *args], cwd=ROOT).returncode
    return subprocess.run(["cmd.exe", "/c", CMD, "python", *args], cwd=WIN.parent, stdin=subprocess.DEVNULL).returncode


def collect():
    """Copy new Windows rows and their files into results/. The copy outside git has no commit, so it is filled in."""
    src = WIN / "results/D1b.jsonl"
    if not src.exists():
        return
    known = {json.loads(line)["run_id"] for line in OUT.read_text().splitlines()} if OUT.exists() else set()
    for line in src.read_text().splitlines():
        row = json.loads(line)
        if row["run_id"] in known:
            continue
        for sub, names in (("timings", (f"{row['run_id']}.csv", f"{row['run_id']}_gpu.csv")),
                           ("layers", (f"{row['run_id']}.json",))):
            for n in names:
                if (WIN / "results" / sub / n).exists():
                    copy(WIN / "results" / sub / n, RESULTS_DIR / sub / n)
        row["repo_commit"] = repo_commit()
        row["dfine_commit"] = row["dfine_commit"] or run(["git", "rev-parse", "HEAD"], DFINE_DIR)
        row["note"] += " Windows copy of the scripts, identical by sha256. repo_commit filled in by d1b_run.py."
        with open(OUT, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def gpu_util():
    return int(run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]))


def wait_idle(limit_s=120):
    """build_trt.py and latency.py stop when GPU utilization is above 10%. Wait for a quiet moment first."""
    t0, seen = time.time(), []
    while time.time() - t0 < limit_s:
        seen.append(gpu_util())
        if len(seen) >= 3 and max(seen[-3:]) <= 10:
            return seen
        time.sleep(1)
    raise SystemExit(f"GPU did not become idle, utilization {seen}")


def host_cpu():
    """Total CPU load of the Windows host in percent, which includes the WSL virtual machine."""
    out = run(["powershell.exe", "-NoProfile", "-Command",
               "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\").PercentProcessorTime"])
    return int(out) if out and out.isdigit() else out


def hardware_scheduling():
    """Card name -> state, from a dxdiag /t report saved by hand in the logs folder. Read-only, None if it is missing."""
    path = WIN.parent / "logs/dxdiag.txt"
    if not path.exists():
        return None
    lines = [line.split(":", 1) for line in path.read_text(errors="replace").splitlines() if ":" in line]
    out, card = {}, None
    for k, v in lines:
        if k.strip() == "Card name":
            card = v.strip()
        elif k.strip() == "Hardware Scheduling" and card:
            out[card] = v.strip()
    return out


def env_step():
    info = {"date": now().isoformat(timespec="seconds")}
    for env in ("wsl2", "windows"):
        if python(env, "scripts/d1b_env.py", "--lock-mhz", str(LOCK_MHZ)):
            raise SystemExit(f"{env}: environment check failed")
        info[env] = json.loads(((ROOT if env == "wsl2" else WIN) / "results/D1b_env_part.json").read_text())
        ((ROOT if env == "wsl2" else WIN) / "results/D1b_env_part.json").unlink()
    info["windows"]["version"] = run(["cmd.exe", "/c", "ver"])
    info["windows"]["power_scheme"] = run(["powercfg.exe", "/getactivescheme"])
    info["windows"]["cpu"] = run(["powershell.exe", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
    info["windows"]["gpu_hardware_scheduling"] = hardware_scheduling()
    a, b = info["wsl2"]["packages"], info["windows"]["packages"]
    plain = lambda v: v.split("+")[0] if v else v
    info["common_packages_with_other_version"] = {k: [a[k], b[k]] for k in sorted(a.keys() & b.keys()) if plain(a[k]) != plain(b[k])}
    (RESULTS_DIR / "D1b_env.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    for env in ("wsl2", "windows"):
        print(env, {k: v for k, v in info[env].items() if k != "packages"})
    print("different versions:", info["common_packages_with_other_version"])


def rows():
    return [json.loads(line) for line in OUT.read_text().splitlines()] if OUT.exists() else []


def builds(precision, env):
    """Engine names of one configuration in build order, D1 builds first."""
    new = [r["run_id"] for r in rows() if "_trt-build_" in r["run_id"] and r["status"] == "valid" and r["clock_mode"] == "locked"
           and r["precision"] == precision and r["env"] == env]
    return (D1_BUILDS[precision] if env == "wsl2" else []) + new


def build_step():
    for precision in ("fp32", "fp16"):
        for env in ("wsl2", "windows"):
            missing = 3 - len(builds(precision, env))
            if missing <= 0:
                continue
            extra = ["--quant-method", "autocast", "--calib-images", "128"] if precision == "fp16" else []
            variant = f"autocast-{env}" if precision == "fp16" else env
            wait_idle()
            code = python(env, "scripts/build_trt.py", ONNX[precision], "--experiment", "D1b", "--precision", precision,
                          "--tf32", TF32[precision], "--variant", variant, "--builds", str(missing), *extra,
                          "--clock-mode", "locked", "--lock-mhz", str(LOCK_MHZ))
            collect()
            if code:
                raise SystemExit(f"build failed: {precision} {env}")
    print(json.dumps({f"{p} {e}": builds(p, e) for p in ONNX for e in ("wsl2", "windows")}, indent=1))


def outputs_step():
    for env in ("wsl2", "windows"):
        engines = [f"engines/{b}.engine" for p in ONNX for b in builds(p, env)]
        wait_idle()
        if python(env, "scripts/d1b_outputs.py", "data/d1b_images", "data/d1b_outputs", *engines):
            raise SystemExit(f"outputs failed: {env}")
    for f in (WIN / "data/d1b_outputs").glob("*.npz"):
        copy(f, ROOT / "data/d1b_outputs" / f.name)


def latency_step(rounds):
    path = RESULTS_DIR / "D1b_sequence.json"
    log = json.loads(path.read_text()) if path.exists() else []
    plan = {(p, e): builds(p, e) for p in ONNX for e in ("wsl2", "windows")}
    if any(len(v) != 3 for v in plan.values()):
        raise SystemExit(f"need 3 builds each: {plan}")
    for k in rounds:
        for config in ("torch", "fp32", "fp16"):
            for env in ("wsl2", "windows"):
                args = ["--experiment", "D1b", "--clock-mode", "locked", "--lock-mhz", str(LOCK_MHZ)]
                engine = None
                if config != "torch":
                    engine = plan[config, env][k - 1]
                    args += ["--backend", "tensorrt", "--engine", f"engines/{engine}.engine", "--precision", config,
                             "--tf32", TF32[config]]
                args += ["--note", f"D1b round {k}, {env}, build {k} of 3." if engine else f"D1b round {k}, {env}."]
                before = {r["run_id"] for r in rows()}
                entry = {"round": k, "config": config, "env": env, "engine": engine, "gpu_util_before": wait_idle(),
                         "host_cpu_pct_before": host_cpu(), "start": now().isoformat(timespec="seconds")}
                entry["exit_code"] = python(env, "scripts/latency.py", *args)
                collect()
                entry["end"] = now().isoformat(timespec="seconds")
                entry["run_ids"] = [r["run_id"] for r in rows() if r["run_id"] not in before]
                log.append(entry)
                path.write_text(json.dumps(log, indent=1) + "\n")
                print(entry, flush=True)
                if entry["exit_code"] or len(entry["run_ids"]) != 3:
                    raise SystemExit("latency run failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["sync", "env", "build", "outputs", "latency"])
    p.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args()
    if args.step == "sync":
        return sync()
    check_code()
    {"env": env_step, "build": build_step, "outputs": outputs_step, "latency": lambda: latency_step(args.rounds)}[args.step]()


if __name__ == "__main__":
    main()
