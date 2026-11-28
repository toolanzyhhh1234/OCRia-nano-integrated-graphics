import os
import re
import threading
import time

PID = re.compile(r"(?:^|_)pid_(\d+)(?:_|$)")


class WindowsTelemetry:
    def __init__(self, pid: int | None = None, interval: float = 0.1):
        import win32pdh

        self.pid = pid or os.getpid()
        self.interval = interval
        self.pdh = win32pdh
        self.query = win32pdh.OpenQuery()
        self.gpu = win32pdh.AddCounter(self.query, r"\GPU Engine(*)\Utilization Percentage")
        self.power = win32pdh.AddCounter(self.query, r"\Power Meter(_Total)\Power")
        self.samples: list[dict] = []
        self.errors: list[str] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.pdh.CollectQueryData(self.query)
        time.sleep(min(self.interval, 0.2))
        self.thread.start()

    def sample(self) -> None:
        self.pdh.CollectQueryData(self.query)
        started = time.perf_counter()
        counters = self.pdh.GetFormattedCounterArray(self.gpu, self.pdh.PDH_FMT_DOUBLE)
        process_gpu = 0.0
        system_gpu = 0.0
        active_processes = {}
        for name, value in counters.items():
            if not value:
                continue
            system_gpu += value
            match = PID.search(name)
            if match:
                pid = int(match.group(1))
                active_processes[pid] = active_processes.get(pid, 0) + value
                if pid == self.pid:
                    process_gpu += value
        _, watts = self.pdh.GetFormattedCounterValue(self.power, self.pdh.PDH_FMT_DOUBLE)
        self.samples.append(
            {
                "timestamp_seconds": started,
                "process_gpu_utilisation_percent": process_gpu,
                "system_gpu_utilisation_percent": system_gpu,
                "active_gpu_processes": active_processes,
                "system_power_watts": watts,
            }
        )

    def _run(self) -> None:
        while not self.stop_event.wait(self.interval):
            try:
                self.sample()
            except Exception as error:
                self.errors.append(str(error))

    def stop(self) -> dict:
        self.stop_event.set()
        self.thread.join(timeout=5)
        try:
            self.sample()
        except Exception as error:
            self.errors.append(str(error))
        self.pdh.CloseQuery(self.query)
        gpu = [sample["process_gpu_utilisation_percent"] for sample in self.samples]
        power = [
            sample["system_power_watts"]
            for sample in self.samples
            if sample["system_power_watts"] > 0
        ]
        return {
            "pid": self.pid,
            "samples": len(self.samples),
            "average_process_gpu_utilisation_percent": sum(gpu) / len(gpu) if gpu else 0,
            "peak_process_gpu_utilisation_percent": max(gpu, default=0),
            "average_system_power_watts": sum(power) / len(power) if power else None,
            "errors": self.errors,
            "raw_samples": self.samples,
        }
