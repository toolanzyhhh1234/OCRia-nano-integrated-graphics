import atexit
import csv
import subprocess
from pathlib import Path


def summarise_power_rows(rows: list[dict], start: float, end: float) -> dict:
    samples = []
    idle = []
    for row in rows:
        try:
            timestamp = float(row["Timestamp"])
            watts = float(row["CPU Power"])
        except (KeyError, TypeError, ValueError):
            continue
        if start + 1 <= timestamp <= end - 1:
            samples.append((timestamp, watts))
        elif timestamp <= start - 1:
            idle.append((timestamp, watts))
    if not samples:
        return {"available": False, "reason": "No package-power samples covered the timed window"}
    active_watts = [sample[1] for sample in samples]
    idle_watts = [sample[1] for sample in idle]
    active_mean = sum(active_watts) / len(active_watts)
    idle_mean = sum(idle_watts) / len(idle_watts) if idle_watts else None
    duration = end - start
    return {
        "available": True,
        "scope": (
            "Intel RAPL CPU package, including iGPU; excludes display, SSD and other system loads"
        ),
        "samples": len(samples),
        "idle_samples": len(idle),
        "active_package_watts": active_mean,
        "idle_package_watts": idle_mean,
        "incremental_package_watts": active_mean - idle_mean if idle_mean is not None else None,
        "active_package_joules": active_mean * duration,
        "incremental_package_joules": (
            (active_mean - idle_mean) * duration if idle_mean is not None else None
        ),
        "energy_estimation": "Mean of 1 Hz RAPL samples over the timed window; not wall power",
    }


class PowerJoularMonitor:
    def __init__(self, executable: Path, output: Path):
        self.executable = executable
        self.output = output
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if not self.executable.exists():
            raise RuntimeError(f"PowerJoular executable not found: {self.executable}")
        self.process = subprocess.Popen(
            [str(self.executable), "-f", str(self.output)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        atexit.register(self._stop_process)

    def _stop_process(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def stop(self, start: float, end: float) -> dict:
        if self.process is None:
            return {"available": False, "reason": "PowerJoular was not started"}
        self._stop_process()
        if not self.output.exists():
            return {"available": False, "reason": "PowerJoular produced no CSV output"}
        with self.output.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return {**summarise_power_rows(rows, start, end), "csv": str(self.output)}
