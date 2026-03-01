"""
Effort balance measurement (Section 3.3).
T_overhead = T_process - T_baseline
E_overhead ≈ P_cpu * T_process + E_other - E_baseline
"""
import time
from typing import Callable, Any, Optional
from contextlib import contextmanager


def measure_time(fn: Callable[[], Any], warmup: int = 2, repeat: int = 10) -> float:
    """Run fn() warmup times then repeat times; return average elapsed seconds."""
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) / repeat


@contextmanager
def measure_overhead(baseline_sec: float = 0.0):
    """
    Context manager to measure processing time and estimate energy.
    Yields (T_process_sec, T_overhead_sec).
    On exit, E_overhead is not computed (would need platform API e.g. Android BatteryManager).
    """
    t0 = time.perf_counter()
    yield lambda: (time.perf_counter() - t0, (time.perf_counter() - t0) - baseline_sec)


def run_and_measure_time(fn: Callable[[], Any], baseline_sec: float = 0.0) -> tuple:
    """
    Run fn once and return (T_process_sec, T_overhead_sec).
    T_overhead = T_process - T_baseline (Section 3.3).
    """
    t0 = time.perf_counter()
    fn()
    t_process = time.perf_counter() - t0
    t_overhead = t_process - baseline_sec
    return t_process, max(0.0, t_overhead)


def estimate_energy_mj(t_process_sec: float, p_cpu_watts: float = 2.0) -> float:
    """
    Estimate energy in millijoules: E ≈ P_cpu * T_process.
    p_cpu_watts: typical mobile CPU power (e.g. 2W). Paper reports ~28.5 mJ for image, ~35.1 mJ for text.
    """
    return (p_cpu_watts * t_process_sec) * 1000.0  # J -> mJ
