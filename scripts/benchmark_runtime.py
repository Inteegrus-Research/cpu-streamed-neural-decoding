#!/usr/bin/env python3
"""Controlled single-sample CPU benchmark for the deployed TCN-V1.

Measures PyTorch, ONNX Runtime model-only latency and full CPU pipeline latency.
The full pipeline includes sqrt(counts), channel normalization, model inference,
and physical-velocity de-normalization. This is not the end-to-end UDP result;
that is measured by benchmark_streaming.py.
"""
from __future__ import annotations
import argparse, csv, json, os, platform, resource, statistics, sys, time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import onnxruntime as ort


def read_f32(path: Path, count: int) -> np.ndarray:
    a = np.fromfile(path, dtype=np.float32)
    if a.size != count:
        raise ValueError(f"{path}: expected {count} float32 values, got {a.size}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values found in {path}")
    return a


def percentile(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if a.size else float("nan")


def stats_for_latency(a: list[float] | np.ndarray, wall_s: float, cpu_s: float,
                      deadline_ms: float) -> dict:
    x = np.asarray(a, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    dx = np.diff(x)
    abs_dx = np.abs(dx)
    deadline_us = deadline_ms * 1000.0
    return {
        "n": int(x.size),
        "latency_us": {
            "mean": float(np.mean(x)), "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
            "min": float(np.min(x)), "p50": percentile(x, 50), "p90": percentile(x, 90),
            "p95": percentile(x, 95), "p99": percentile(x, 99),
            "p99_9": percentile(x, 99.9), "max": float(np.max(x)),
        },
        "latency_jitter": {
            "definition": "successive measured call-latency differences; not input stream period jitter",
            "mean_abs_delta_us": float(np.mean(abs_dx)) if abs_dx.size else 0.0,
            "p95_abs_delta_us": percentile(abs_dx, 95) if abs_dx.size else 0.0,
            "p99_abs_delta_us": percentile(abs_dx, 99) if abs_dx.size else 0.0,
            "std_delta_us": float(np.std(dx, ddof=1)) if dx.size > 1 else 0.0,
        },
        "deadline_ms": deadline_ms,
        "deadline_misses": int(np.count_nonzero(x > deadline_us)),
        "deadline_miss_rate": float(np.mean(x > deadline_us)),
        "wall_elapsed_s": float(wall_s),
        "wall_throughput_calls_s": float(x.size / wall_s) if wall_s > 0 else None,
        "process_cpu_s": float(cpu_s),
        "average_cpu_cores_used": float(cpu_s / wall_s) if wall_s > 0 else None,
        "peak_rss_kib_linux": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }


# Exact TCN-V1 used by export/export_deploy.py.
class Chomp1d(torch.nn.Module):
    def __init__(self, n: int):
        super().__init__(); self.n = n
    def forward(self, x):
        return x if self.n == 0 else x[:, :, :-self.n].contiguous()


class TemporalBlock(torch.nn.Module):
    def __init__(self, cin: int, cout: int, k: int, d: int, drop: float = 0.10):
        super().__init__(); p = (k - 1) * d
        self.c1 = torch.nn.Conv1d(cin, cout, k, padding=p, dilation=d)
        self.ch1 = Chomp1d(p); self.a1 = torch.nn.ReLU(); self.do1 = torch.nn.Dropout(drop)
        self.c2 = torch.nn.Conv1d(cout, cout, k, padding=p, dilation=d)
        self.ch2 = Chomp1d(p); self.a2 = torch.nn.ReLU(); self.do2 = torch.nn.Dropout(drop)
        self.ds = torch.nn.Conv1d(cin, cout, 1) if cin != cout else None
        self.af = torch.nn.ReLU()
    def forward(self, x):
        r = x if self.ds is None else self.ds(x)
        z = self.do1(self.a1(self.ch1(self.c1(x))))
        z = self.do2(self.a2(self.ch2(self.c2(z))))
        return self.af(z + r)


class TCNDecoder(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        sizes = (32, 64, 64, 64)
        self.tcn = torch.nn.Sequential(*[
            TemporalBlock(channels if i == 0 else sizes[i-1], cout, 3, 2**i, 0.10)
            for i, cout in enumerate(sizes)
        ])
        self.head = torch.nn.Linear(sizes[-1], 2)
    def forward(self, x):
        return self.head(self.tcn(x.transpose(1, 2))[:, :, -1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=10000)
    ap.add_argument("--parity-samples", type=int, default=256)
    ap.add_argument("--deadline-ms", type=float, default=20.0)
    ap.add_argument("--ort-threads", type=int, default=1)
    args = ap.parse_args()

    root = args.root.resolve()
    out = (args.out or (root / "results/system_benchmarks/runtime")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    deploy = root / "deployment"
    model_path = deploy / "model/tcn_v1.onnx"
    ckpt_path = deploy / "model/tcn_v1.pt"
    gold = deploy / "golden"
    stats = deploy / "stats"
    needed = [model_path, ckpt_path, gold / "stream_windows_counts.npy",
              gold / "stream_true_velocity.npy", gold / "stream_reference_prediction.npy",
              stats / "neural_mu.bin", stats / "neural_sigma.bin",
              stats / "velocity_mu.bin", stats / "velocity_sigma.bin"]
    for p in needed:
        if not p.is_file(): raise FileNotFoundError(f"Required deployment artifact missing: {p}")
    if args.warmup < 0 or args.repeats < 100 or args.parity_samples < 1:
        raise ValueError("Use warmup >= 0, repeats >= 100, parity-samples >= 1")

    # Keep CPU measurements stable and aligned to the C++ runtime's one-thread ORT setup.
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.manual_seed(0); np.random.seed(0)

    raw = np.load(gold / "stream_windows_counts.npy", mmap_mode="r")
    if raw.ndim != 3 or tuple(raw.shape[1:]) != (64, 21):
        raise ValueError(f"Expected stream_windows_counts [N,64,21]; got {raw.shape}")
    if len(raw) < 2: raise ValueError("Need at least two windows for benchmark")
    C = int(raw.shape[2])
    mu = read_f32(stats / "neural_mu.bin", C)
    sigma = read_f32(stats / "neural_sigma.bin", C)
    vmu = read_f32(stats / "velocity_mu.bin", 2)
    vsigma = read_f32(stats / "velocity_sigma.bin", 2)
    if np.any(sigma <= 0) or np.any(vsigma <= 0): raise ValueError("Normalization standard deviations must be positive")

    def preprocess(count_window: np.ndarray) -> np.ndarray:
        s = np.sqrt(np.maximum(np.asarray(count_window, dtype=np.float32), 0.0))
        return np.ascontiguousarray((s - mu[None, :]) / sigma[None, :], dtype=np.float32)

    # Reconstruct the exact trained TCN model from the deployment checkpoint.
    model = TCNDecoder(C).cpu().eval()
    try: ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError: ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    if params != 76066:
        raise AssertionError(f"Expected 76,066 parameters for deployed TCN-V1; found {params}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(args.ort_threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    declared_input = session.get_inputs()[0].shape
    declared_output = session.get_outputs()[0].shape

    # Use diverse raw windows without materializing the full dataset in RAM.
    sample_n = min(len(raw), max(args.parity_samples, 1024))
    norm_samples = np.stack([preprocess(raw[i]) for i in range(sample_n)]).astype(np.float32)
    parity_n = min(args.parity_samples, sample_n)
    torch_preds, ort_preds = [], []
    with torch.inference_mode():
        for i in range(parity_n):
            x = norm_samples[i:i+1]
            y_pt = model(torch.from_numpy(x)).cpu().numpy()
            y_ort = session.run([out_name], {inp_name: x})[0]
            torch_preds.append(y_pt[0]); ort_preds.append(y_ort[0])
    pt_arr, ort_arr = np.asarray(torch_preds), np.asarray(ort_preds)
    parity_delta = pt_arr - ort_arr
    parity = {
        "model": "TCN-V1", "channels": C, "window_bins": 64, "parameters": params,
        "parity_samples": parity_n, "providers": session.get_providers(),
        "onnx_input_name": inp_name, "onnx_output_name": out_name,
        "onnx_input_shape": declared_input, "onnx_output_shape": declared_output,
        "normalized_output_max_abs_error": float(np.max(np.abs(parity_delta))),
        "normalized_output_rmse": float(np.sqrt(np.mean(parity_delta**2))),
        "physical_output_max_abs_error": float(np.max(np.abs(parity_delta * vsigma[None, :]))),
        "physical_output_rmse": float(np.sqrt(np.mean((parity_delta * vsigma[None, :])**2))),
        "tolerance_max_abs": 1e-5,
        "pass": bool(np.max(np.abs(parity_delta)) < 1e-5),
    }
    (out / "pytorch_onnx_equivalence.json").write_text(json.dumps(parity, indent=2))
    if not parity["pass"]:
        raise AssertionError(f"PyTorch/ONNX equivalence failed: {parity}")

    # Benchmark the same input sequence for all modes.
    sample_n = len(norm_samples)
    records: list[dict] = []
    summaries: dict[str, dict] = {}

    def run_mode(name: str, call: Callable[[int], None], repeats: int):
        for i in range(args.warmup): call(i % sample_n)
        lat_us: list[float] = []
        wall0 = time.perf_counter(); cpu0 = time.process_time()
        for i in range(repeats):
            j = i % sample_n
            t0 = time.perf_counter_ns(); call(j); t1 = time.perf_counter_ns()
            lat_us.append((t1 - t0) / 1000.0)
        wall_s = time.perf_counter() - wall0; cpu_s = time.process_time() - cpu0
        summaries[name] = stats_for_latency(lat_us, wall_s, cpu_s, args.deadline_ms)
        summaries[name]["mode"] = name
        for i, val in enumerate(lat_us): records.append({"mode": name, "iteration": i, "latency_us": val})
        print(f"{name:28s} P50={summaries[name]['latency_us']['p50']:.2f} us "
              f"P99={summaries[name]['latency_us']['p99']:.2f} us "
              f"P99.9={summaries[name]['latency_us']['p99_9']:.2f} us "
              f"max={summaries[name]['latency_us']['max']:.2f} us "
              f"throughput={summaries[name]['wall_throughput_calls_s']:.1f}/s")

    def torch_model_only(i: int) -> None:
        with torch.inference_mode(): model(torch.from_numpy(norm_samples[i:i+1]))
    def ort_model_only(i: int) -> None:
        session.run([out_name], {inp_name: norm_samples[i:i+1]})
    def torch_pipeline(i: int) -> None:
        x = preprocess(raw[i % len(raw)])[None, ...]
        with torch.inference_mode(): y = model(torch.from_numpy(x)).numpy()[0]
        _ = y * vsigma + vmu
    def ort_pipeline(i: int) -> None:
        x = preprocess(raw[i % len(raw)])[None, ...]
        y = session.run([out_name], {inp_name: x})[0][0]
        _ = y * vsigma + vmu

    print(f"Device: CPU | channels={C} | params={params} | warmup={args.warmup} | repeats={args.repeats}")
    run_mode("pytorch_model_only", torch_model_only, args.repeats)
    run_mode("onnxruntime_model_only", ort_model_only, args.repeats)
    run_mode("pytorch_full_pipeline", torch_pipeline, args.repeats)
    run_mode("onnxruntime_full_pipeline", ort_pipeline, args.repeats)

    with (out / "latency_samples.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "iteration", "latency_us"]); w.writeheader(); w.writerows(records)

    try:
        import psutil
        vm = psutil.virtual_memory()._asdict()
        proc = psutil.Process()
        memory = {"rss_bytes_after": int(proc.memory_info().rss), "system_memory": {k: int(v) if isinstance(v, (int, np.integer)) else v for k, v in vm.items()}}
    except Exception as e:
        memory = {"note": f"psutil unavailable; peak RSS remains in each mode: {e}"}

    env = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S%z"),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "python": sys.version,
        "numpy": np.__version__, "torch": torch.__version__, "onnxruntime": ort.__version__,
        "onnxruntime_providers": session.get_providers(), "cpu_count_logical": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "ort_intra_op_threads": args.ort_threads, "ort_inter_op_threads": 1,
        "raw_windows_shape": list(raw.shape), "deadline_ms": args.deadline_ms,
        "warmup_calls_per_mode": args.warmup, "repeats_per_mode": args.repeats,
        "runtime_scope": "single-sample local CPU inference; UDP/server timing measured separately",
    }
    summary = {"environment": env, "equivalence": parity, "benchmarks": summaries, "memory": memory}
    (out / "runtime_benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "environment.json").write_text(json.dumps(env, indent=2, default=str))
    print(f"\nSaved runtime metrics: {out}")
    return 0

if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
