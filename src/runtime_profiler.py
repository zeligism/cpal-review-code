
import csv
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class RuntimeProfilerConfig:
    enabled: bool = False
    output_file: str | None = None
    csv_output_file: str | None = None
    warmup_steps: int = 0
    trace_steps: int = 0
    trace_dir: str | None = None
    profile_name: str = "runtime"


class RuntimeProfiler:
    PHASE_FIELD_BY_NAME = {
        "forward": "forward_time_s",
        "backward": "backward_time_s",
        "optimizer": "optimizer_time_s",
        "projection_metric": "projection_metric_time_s",
    }

    def __init__(self, config: RuntimeProfilerConfig):
        self.config = config
        self.enabled = bool(config.enabled)

        self.output_file = Path(config.output_file) if config.output_file else None
        self.csv_output_file = Path(config.csv_output_file) if config.csv_output_file else None
        if self.csv_output_file is None and self.output_file is not None:
            self.csv_output_file = self.output_file.with_suffix(".csv")

        self.warmup_steps = max(0, int(config.warmup_steps))
        self.trace_steps = max(0, int(config.trace_steps))
        self.trace_dir = Path(config.trace_dir) if config.trace_dir else None
        self.profile_name = config.profile_name
        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))

        self.step_records: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}
        self._current_step: dict[str, Any] | None = None
        self._run_started = False
        self._run_start_time = 0.0

        self._trace_profiler = None
        self._trace_output_file: Path | None = None

    @staticmethod
    def _normalize_phase_name(phase: str) -> str:
        return str(phase).strip().lower().replace("-", "_")

    @classmethod
    def from_dict(cls, config: dict[str, Any], profile_name: str = "runtime") -> "RuntimeProfiler":
        return cls(
            RuntimeProfilerConfig(
                enabled=bool(config.get("enabled", False)),
                output_file=config.get("output_file"),
                csv_output_file=config.get("csv_output_file"),
                warmup_steps=int(config.get("warmup_steps", 0)),
                trace_steps=int(config.get("trace_steps", 0)),
                trace_dir=config.get("trace_dir"),
                profile_name=profile_name,
            )
        )

    def with_output_defaults(self, output_dir: Path) -> "RuntimeProfiler":
        if self.output_file is None:
            self.output_file = output_dir / "profile.json"
        if self.csv_output_file is None:
            self.csv_output_file = output_dir / "profile.csv"
        if self.trace_dir is None and self.trace_steps > 0:
            self.trace_dir = output_dir / "trace"
        return self

    def start(self) -> None:
        if not self.enabled or self._run_started:
            return

        self._run_started = True
        self._run_start_time = time.perf_counter()
        self._maybe_start_trace()

    def _maybe_start_trace(self) -> None:
        if self.trace_steps <= 0:
            return
        if not hasattr(torch, "profiler"):
            return

        trace_dir = self.trace_dir
        if trace_dir is None:
            if self.output_file is None:
                return
            trace_dir = self.output_file.parent / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        self._trace_output_file = trace_dir / f"{self.profile_name}_trace.json"

        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        schedule = torch.profiler.schedule(
            wait=self.warmup_steps,
            warmup=0,
            active=max(1, self.trace_steps),
            repeat=1,
        )

        def _on_trace_ready(profiler):
            profiler.export_chrome_trace(str(self._trace_output_file))

        self._trace_profiler = torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            on_trace_ready=_on_trace_ready,
            profile_memory=torch.cuda.is_available(),
            record_shapes=False,
            with_stack=False,
        )
        self._trace_profiler.__enter__()

    def _maybe_stop_trace(self) -> None:
        if self._trace_profiler is None:
            return
        self._trace_profiler.__exit__(None, None, None)
        self._trace_profiler = None

    def start_step(self, global_step: int | None = None) -> None:
        if not self.enabled:
            return
        if not self._run_started:
            self.start()

        if self._current_step is not None:
            self.end_step()

        step_index = len(self.step_records)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if torch.cuda.is_available() and step_index == self.warmup_steps:
            torch.cuda.reset_peak_memory_stats()

        self._current_step = {
            "global_step": int(global_step) if global_step is not None else len(self.step_records),
            "start_time": time.perf_counter(),
            "metrics": {},
            "phase_times_s": {},
            "phase_starts": {},
        }

    def record_step_metrics(self, metrics: dict[str, float | int]) -> None:
        if not self.enabled or self._current_step is None:
            return
        current_metrics = self._current_step.setdefault("metrics", {})
        for key, value in metrics.items():
            current_metrics[key] = float(value)

    def record_phase_time(self, phase: str, duration_s: float) -> None:
        if not self.enabled or self._current_step is None:
            return
        normalized_phase = self._normalize_phase_name(phase)
        phase_times = self._current_step.setdefault("phase_times_s", {})
        phase_times[normalized_phase] = float(phase_times.get(normalized_phase, 0.0) + max(float(duration_s), 0.0))

    def start_phase(self, phase: str) -> None:
        if not self.enabled or self._current_step is None:
            return
        normalized_phase = self._normalize_phase_name(phase)
        phase_starts = self._current_step.setdefault("phase_starts", {})
        phase_starts[normalized_phase] = time.perf_counter()

    def end_phase(self, phase: str) -> None:
        if not self.enabled or self._current_step is None:
            return
        normalized_phase = self._normalize_phase_name(phase)
        phase_starts = self._current_step.setdefault("phase_starts", {})
        start_time = phase_starts.pop(normalized_phase, None)
        if start_time is None:
            return
        self.record_phase_time(normalized_phase, time.perf_counter() - start_time)

    @contextmanager
    def phase(self, phase: str):
        self.start_phase(phase)
        try:
            yield
        finally:
            self.end_phase(phase)

    def end_step(self) -> None:
        if not self.enabled:
            return
        if self._current_step is None:
            return

        cuda_peak_allocated_bytes = 0
        cuda_peak_reserved_bytes = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
            cuda_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())

        step_index = len(self.step_records)
        wall_time_s = time.perf_counter() - self._current_step["start_time"]
        step_metrics = dict(self._current_step.get("metrics") or {})
        phase_times = dict(self._current_step.get("phase_times_s") or {})

        projection_metric_time_s = float(step_metrics.get("projection_metric_time_s", 0.0))
        if projection_metric_time_s <= 0.0:
            projection_metric_time_s = float(step_metrics.get("projection_time_s", 0.0))
            projection_metric_time_s += float(step_metrics.get("metric_time_s", 0.0))
        if projection_metric_time_s > 0.0:
            phase_times["projection_metric"] = float(
                phase_times.get("projection_metric", 0.0) + projection_metric_time_s
            )

        step_record = {
            "step_index": step_index,
            "global_step": self._current_step["global_step"],
            "is_warmup": step_index < self.warmup_steps,
            "wall_time_s": float(wall_time_s),
            "cuda_peak_allocated_bytes": int(cuda_peak_allocated_bytes),
            "cuda_peak_reserved_bytes": int(cuda_peak_reserved_bytes),
            "phase_times_s": phase_times,
            "metrics": step_metrics,
        }
        for phase_name, field_name in self.PHASE_FIELD_BY_NAME.items():
            step_record[field_name] = float(phase_times.get(phase_name, 0.0))
        self.step_records.append(step_record)
        self._current_step = None

        if self._trace_profiler is not None:
            self._trace_profiler.step()

    @staticmethod
    def _summarize(values: list[float]) -> dict[str, float]:
        if not values:
            return {"sum": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
        return {
            "sum": float(sum(values)),
            "mean": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }

    def _ensure_output_dirs(self) -> None:
        if self.output_file is not None:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
        if self.csv_output_file is not None:
            self.csv_output_file.parent.mkdir(parents=True, exist_ok=True)

    def finalize(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "steps": []}

        if self._current_step is not None:
            self.end_step()

        self._maybe_stop_trace()

        all_steps = list(self.step_records)
        measured_steps = [record for record in all_steps if not record["is_warmup"]]

        total_runtime_s = 0.0
        if self._run_started:
            total_runtime_s = time.perf_counter() - self._run_start_time

        metric_samples: dict[str, list[float]] = {}
        for record in measured_steps:
            metrics = record.get("metrics") or {}
            if not isinstance(metrics, dict):
                continue
            for key, value in metrics.items():
                metric_samples.setdefault(key, []).append(float(value))

        timings = {
            "wall_time_s": self._summarize([float(record["wall_time_s"]) for record in measured_steps]),
        }
        phase_timings: dict[str, dict[str, float]] = {}
        for phase_name, field_name in self.PHASE_FIELD_BY_NAME.items():
            phase_summary = self._summarize([float(record.get(field_name, 0.0)) for record in measured_steps])
            timings[field_name] = phase_summary
            phase_timings[phase_name] = phase_summary

        report = {
            "schema_version": 3,
            "metadata": self.metadata,
            "enabled": True,
            "profile_name": self.profile_name,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "rank": self.rank,
            "world_size": self.world_size,
            "warmup_steps": int(self.warmup_steps),
            "trace_steps": int(self.trace_steps),
            "num_steps": int(len(all_steps)),
            "num_measured_steps": int(len(measured_steps)),
            "total_runtime_s": float(total_runtime_s),
            "timings": timings,
            "phase_timings_s": phase_timings,
            "metrics": {key: self._summarize(values) for key, values in metric_samples.items()},
            "memory": {
                "max_cuda_peak_allocated_bytes": int(
                    max((record["cuda_peak_allocated_bytes"] for record in measured_steps), default=0)
                ),
                "max_cuda_peak_reserved_bytes": int(
                    max((record["cuda_peak_reserved_bytes"] for record in measured_steps), default=0)
                ),
                "max_cuda_peak_allocated_including_warmup_bytes": int(
                    max((record["cuda_peak_allocated_bytes"] for record in all_steps), default=0)
                ),
                "max_cuda_peak_reserved_including_warmup_bytes": int(
                    max((record["cuda_peak_reserved_bytes"] for record in all_steps), default=0)
                ),
                "measured_scope": "Training after warmup; allocator peaks reset at first measured step.",
                "including_warmup_scope": "Training including warmup and any allocator history observed before the reset. Not a guaranteed process-startup/model-loading peak; excludes final validation. CUDA allocator bytes only, not device/NVML total memory.",
            },
            "trace_file": str(self._trace_output_file) if self._trace_output_file is not None else None,
            "steps": all_steps,
        }

        self._ensure_output_dirs()
        if self.output_file is not None:
            self.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if self.csv_output_file is not None:
            fieldnames = [
                "step_index",
                "global_step",
                "is_warmup",
                "wall_time_s",
                "forward_time_s",
                "backward_time_s",
                "optimizer_time_s",
                "projection_metric_time_s",
                "cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes",
            ]
            with self.csv_output_file.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for record in all_steps:
                    writer.writerow({key: record.get(key) for key in fieldnames})

        return report


__all__ = [
    "RuntimeProfiler",
    "RuntimeProfilerConfig",
]
