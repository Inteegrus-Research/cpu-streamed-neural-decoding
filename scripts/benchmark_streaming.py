#!/usr/bin/env python3
"""Headless, paced C++/ONNX Runtime UDP streaming benchmark.

Uses the deployed C++ server and exact deployment replay windows. It streams at
50 Hz, resets between reconstructed contiguous trial chains, and repeats chains
only as needed to reach --cycles (default 30,000 = 10 minutes at 50 Hz). Repeated
cycles are a SYSTEM LOAD TEST, not additional independent model test samples.
"""
from __future__ import annotations
import argparse, csv, json, os, platform, signal, socket, struct, subprocess, sys, time, traceback
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

# Use the canonical Phase-8 wire protocol shared with the established sender.
from phase8_protocol import pack_done, pack_neural, pack_reset, pack_seed
_PRED_HEADER = struct.Struct("<4sHHQQQQffff")


def reconstruct_chains(windows: np.ndarray) -> list[list[int]]:
    """Recover exact-overlap chains; never concatenate across trial breaks."""
    n = len(windows)
    prefix_map: dict[bytes, list[int]] = {}
    for j in range(n):
        prefix_map.setdefault(windows[j, :-1].tobytes(order="C"), []).append(j)
    succ = [-1] * n
    indegree = [0] * n
    for i in range(n):
        candidates = [j for j in prefix_map.get(windows[i, 1:].tobytes(order="C"), []) if j != i]
        if len(candidates) == 1:
            succ[i] = candidates[0]
            indegree[candidates[0]] += 1
    starts = [i for i in range(n) if indegree[i] == 0]
    chains: list[list[int]] = []
    claimed: set[int] = set()
    for start in starts:
        chain: list[int] = []; seen: set[int] = set(); cur = start
        while cur != -1 and cur not in seen and cur not in claimed:
            seen.add(cur); claimed.add(cur); chain.append(cur); cur = succ[cur]
        if chain: chains.append(chain)
    chains.sort(key=len, reverse=True)
    return chains


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else float("nan")


def metric_vector(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0: return {"n": 0}
    return {"n": int(x.size), "mean": float(np.mean(x)),
            "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
            "min": float(np.min(x)), "p50": pct(x, 50), "p90": pct(x, 90),
            "p95": pct(x, 95), "p99": pct(x, 99), "p99_9": pct(x, 99.9),
            "max": float(np.max(x))}


def read_proc(pid: int) -> dict[str, float | int | None]:
    """Read process CPU time/RSS from /proc; avoids third-party psutil dependency."""
    cpu_s: float | None = None
    rss_bytes: int | None = None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        rest = stat[stat.rfind(")") + 2:].split()
        # rest[0] is field 3 (state); fields 14+15 are rest indexes 11+12.
        ticks = int(rest[11]) + int(rest[12])
        cpu_s = ticks / float(os.sysconf("SC_CLK_TCK"))
    except Exception:
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_bytes = int(line.split()[1]) * 1024
                break
    except Exception:
        pass
    return {"cpu_seconds": cpu_s, "rss_bytes": rss_bytes}


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def accuracy_summary(truth: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    err = pred - truth
    denom = float(np.sum((truth - np.mean(truth, axis=0, keepdims=True))**2))
    r2 = float(1.0 - np.sum(err**2)/denom) if denom > 1e-12 else float("nan")
    return {"n_stream_rows_including_replays": int(len(truth)),
            "mean_axis_pearson_r": float(np.nanmean([pearson(truth[:,0], pred[:,0]), pearson(truth[:,1], pred[:,1])])),
            "vx_pearson_r": pearson(truth[:,0], pred[:,0]), "vy_pearson_r": pearson(truth[:,1], pred[:,1]),
            "R2": r2, "RMSE": float(np.sqrt(np.mean(err**2))),
            "MAE": float(np.mean(np.abs(err))), "max_abs_error": float(np.max(np.abs(err)))}


def make_segments(chains: list[list[int]], cycles: int) -> list[list[int]]:
    valid = [c for c in chains if len(c) >= 2]
    if not valid: raise RuntimeError("No contiguous chain of at least two windows; refusing to stitch trials.")
    # Chains are longest-first from reconstruct_chains. Use each original chain
    # once before cycling back, resetting the decoder state at every segment.
    segments: list[list[int]] = []
    remaining = cycles; k = 0
    while remaining > 0:
        chain = valid[k % len(valid)]
        take = min(len(chain), remaining)
        segments.append(chain[:take])
        remaining -= take
        k += 1
    return segments


def _nrd_assert_server_alive(proc, server_log: Path) -> None:
    code = proc.poll()
    if code is not None:
        try:
            tail = server_log.read_text(errors="replace")[-3000:]
        except Exception:
            tail = "<server log unavailable>"
        raise RuntimeError(f"C++ server exited during streaming (code={code}).\nServer log tail:\n{tail}")


def _nrd_drain_telemetry(rx) -> None:
    # Drain predictions produced for preceding packets so a seed acknowledgement
    # cannot be confused with an older reply. The C++ server sends PRED packets
    # to the configured telemetry port after each accepted inference.
    while True:
        try:
            data, _ = rx.recvfrom(65535)
        except BlockingIOError:
            return
        except OSError:
            return
        if len(data) >= _PRED_HEADER.size and data[:4] == b"PRED":
            continue


def _nrd_wait_seed_ack(rx, expected_seq: int, proc, server_log: Path, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _nrd_assert_server_alive(proc, server_log)
        try:
            data, _ = rx.recvfrom(65535)
        except BlockingIOError:
            time.sleep(0.0005)
            continue
        if len(data) < _PRED_HEADER.size or data[:4] != b"PRED":
            continue
        try:
            fields = _PRED_HEADER.unpack_from(data)
        except struct.error:
            continue
        # PredPacket fields: magic, version, reserved, replay_seq, source_index,
        # source_send_ns, recv_ns, inference_us, total_us, vx, vy.
        if fields[3] == expected_seq:
            return
    _nrd_assert_server_alive(proc, server_log)
    raise RuntimeError(f"No C++ PRED acknowledgement for SEED sequence {expected_seq} within {timeout_s:.1f}s. Check canonical packet format, port conflicts, and server log: {server_log}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--server", type=Path, default=None)
    ap.add_argument("--cycles", type=int, default=30000, help="number of C++ inferences; 30000 is 10 min at 50 Hz")
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--deadline-ms", type=float, default=20.0)
    ap.add_argument("--neural-port", type=int, default=int(os.getenv("NRD_BENCH_NEURAL_PORT", "15505")))
    ap.add_argument("--telemetry-port", type=int, default=int(os.getenv("NRD_BENCH_TELEMETRY_PORT", "15506")))
    ap.add_argument("--reset-gap-ms", type=float, default=80.0)
    args = ap.parse_args()

    root = args.root.resolve()
    out = (args.out or root / "results/system_benchmarks/streaming").resolve()
    server = (args.server or root / "cpp/build_phase8/nrd_stream_server").resolve()
    deploy = root / "deployment"; gold = deploy / "golden"; stats = deploy / "stats"
    model = deploy / "model/tcn_v1.onnx"
    out.mkdir(parents=True, exist_ok=True)
    if args.cycles < 100 or args.rate <= 0 or args.deadline_ms <= 0: raise ValueError("Invalid cycles/rate/deadline")
    if args.neural_port == args.telemetry_port: raise ValueError("UDP neural and telemetry ports must differ")
    for p in [server, model, gold / "stream_windows_counts.npy", gold / "stream_true_velocity.npy",
              gold / "stream_reference_prediction.npy", stats / "neural_mu.bin", stats / "neural_sigma.bin",
              stats / "velocity_mu.bin", stats / "velocity_sigma.bin"]:
        if not p.is_file(): raise FileNotFoundError(f"Required file missing: {p}")
    raw_windows = np.load(gold / "stream_windows_counts.npy", mmap_mode="r")
    truth_all = np.load(gold / "stream_true_velocity.npy", mmap_mode="r")
    reference_all = np.load(gold / "stream_reference_prediction.npy", mmap_mode="r")
    if raw_windows.ndim != 3 or tuple(raw_windows.shape[1:]) != (64, 21):
        raise ValueError(f"Expected [N,64,21] raw deployment windows, got {raw_windows.shape}")
    if truth_all.shape != (len(raw_windows), 2) or reference_all.shape != (len(raw_windows), 2):
        raise ValueError("Truth/reference arrays must align with windows as [N,2]")

    chains = reconstruct_chains(raw_windows)
    valid_chains = [c for c in chains if len(c) >= 2]
    segments = make_segments(valid_chains, args.cycles)
    source_order = np.asarray([i for segment in segments for i in segment], dtype=np.int64)
    segment_starts = np.cumsum([0] + [len(seg) for seg in segments[:-1]]).astype(np.int64)
    if len(source_order) != args.cycles: raise AssertionError("Source order length does not match cycles")
    np.save(out / "stream_source_order.npy", source_order)
    np.save(out / "stream_segment_starts.npy", segment_starts)
    chain_manifest = {
        "benchmark_kind": "replayed held-out test windows; system-load test only",
        "source_windows_shape": list(raw_windows.shape), "source_contiguous_chains_ge_2": len(valid_chains),
        "source_chain_lengths_desc": [len(c) for c in valid_chains],
        "segments_used": len(segments), "segment_lengths": [len(s) for s in segments],
        "cycles_requested": args.cycles, "cycles_scheduled": len(source_order), "rate_hz": args.rate,
        "nominal_duration_s": args.cycles / args.rate, "causal_context_preserved": True,
        "decoder_state_reset_between_segments": True, "cross_trial_stitching": False,
        "repeat_windows_if_needed": len(source_order) > len(set(source_order)),
        "important": "Cycles are repeated as needed to sustain the systems benchmark; repeated rows are not independent scientific samples."
    }
    (out / "stream_chain_summary.json").write_text(json.dumps(chain_manifest, indent=2))

    # The deployed C++ program writes to ./results/phase8 relative to its cwd.
    # Isolate this run so existing phase8 demo logs are never overwritten.
    work = out / "server_workdir"; server_results = work / "results/phase8"
    server_results.mkdir(parents=True, exist_ok=True)
    for f in server_results.iterdir():
        if f.is_file(): f.unlink()
    server_log = out / "cpp_server.log"
    cmd = [str(server), str(model), "21", str(args.neural_port), str(args.telemetry_port),
           str(stats / "neural_mu.bin"), str(stats / "neural_sigma.bin"),
           str(stats / "velocity_mu.bin"), str(stats / "velocity_sigma.bin")]
    with server_log.open("w") as logf:
        telemetry_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        telemetry_sock.bind(("127.0.0.1", args.telemetry_port))
        telemetry_sock.setblocking(False)
        proc = subprocess.Popen(cmd, cwd=work, stdout=logf, stderr=subprocess.STDOUT)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        addr = ("127.0.0.1", args.neural_port)
        resource_rows: list[dict[str, Any]] = []
        send_rows: list[dict[str, Any]] = []
        send_ns_values: list[int] = []
        send_starts: set[int] = set(map(int, segment_starts.tolist()))
        reset_gap = max(0.0, args.reset_gap_ms / 1000.0)
        period_ns = int(round(1e9 / args.rate))
        parent_pid = os.getpid()
        try:
            time.sleep(0.8)
            if proc.poll() is not None:
                raise RuntimeError(f"C++ server exited before input (code={proc.returncode}); inspect {server_log}")
            # Start measured elapsed time only after the C++ server is listening.
            t_run0 = time.monotonic()
            next_resource_t = t_run0 + 1.0
            previous_sample_t = t_run0
            previous = {"server": read_proc(proc.pid), "controller": read_proc(parent_pid)}
            seq = 0
            for seg_no, segment in enumerate(segments):
                _nrd_assert_server_alive(proc, server_log)
                if seg_no > 0:
                    _nrd_drain_telemetry(telemetry_sock)
                    sock.sendto(pack_reset(), addr)
                    time.sleep(reset_gap)
                    _nrd_assert_server_alive(proc, server_log)
                # A SEED packet restores the exact causal 64-bin input context.
                segment_anchor_ns = time.monotonic_ns()
                src_idx = int(segment[0]); src_ns = time.monotonic_ns()
                sock.sendto(pack_seed(seq, src_idx, src_ns, np.asarray(raw_windows[src_idx], dtype=np.float32)), addr)
                # Do not send NRD1 until C++ confirms it accepted this SEED.
                _nrd_wait_seed_ack(telemetry_sock, seq, proc, server_log)
                send_rows.append({"replay_seq": seq, "source_index": src_idx, "packet_type": "SEED",
                                  "segment_start": 1, "scheduled_send_ns": segment_anchor_ns,
                                  "actual_send_ns": src_ns, "send_lateness_us": 0.0, "inter_send_us": float("nan")})
                send_ns_values.append(src_ns); seq += 1
                for pos, src_idx0 in enumerate(segment[1:], start=1):
                    _nrd_assert_server_alive(proc, server_log)
                    _nrd_drain_telemetry(telemetry_sock)
                    due_ns = segment_anchor_ns + pos * period_ns
                    while True:
                        now_ns = time.monotonic_ns(); left = due_ns - now_ns
                        if left <= 0: break
                        if left > 400_000: time.sleep((left - 250_000) / 1e9)
                        else: pass  # short final spin for better 50-Hz phase alignment
                    src_idx = int(src_idx0); src_ns = time.monotonic_ns()
                    sock.sendto(pack_neural(seq, src_idx, src_ns,
                                            np.asarray(raw_windows[src_idx, -1], dtype=np.float32)), addr)
                    interval_us = (src_ns - send_ns_values[-1]) / 1000.0
                    send_rows.append({"replay_seq": seq, "source_index": src_idx, "packet_type": "NRD1",
                                      "segment_start": 0, "scheduled_send_ns": due_ns,
                                      "actual_send_ns": src_ns, "send_lateness_us": (src_ns - due_ns) / 1000.0,
                                      "inter_send_us": interval_us})
                    send_ns_values.append(src_ns); seq += 1
                    if seq >= args.cycles: break
                    now_mono = time.monotonic()
                    if now_mono >= next_resource_t:
                        s_now = read_proc(proc.pid); c_now = read_proc(parent_pid)
                        dt = now_mono - previous_sample_t
                        def cpu_pct(old, new):
                            a, b = old.get("cpu_seconds"), new.get("cpu_seconds")
                            return ((b - a) / dt * 100.0) if a is not None and b is not None and dt > 0 else None
                        resource_rows.append({"elapsed_s": now_mono - t_run0,
                            "server_cpu_percent_one_core": cpu_pct(previous["server"], s_now),
                            "controller_cpu_percent_one_core": cpu_pct(previous["controller"], c_now),
                            "server_rss_bytes": s_now.get("rss_bytes"),
                            "controller_rss_bytes": c_now.get("rss_bytes")})
                        previous = {"server": s_now, "controller": c_now}; previous_sample_t = now_mono; next_resource_t = now_mono + 1.0
                if seq >= args.cycles: break
            sock.sendto(pack_done(), addr)
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise RuntimeError("C++ server did not exit after DONE packet")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=3)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            raise
        finally:
            sock.close()
            telemetry_sock.close()
        t_run1 = time.monotonic()

    if seq != args.cycles:
        raise RuntimeError(f"Sent {seq} samples, expected {args.cycles}")
    (out / "sender_timing.csv").parent.mkdir(parents=True, exist_ok=True)
    with (out / "sender_timing.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(send_rows[0].keys())); w.writeheader(); w.writerows(send_rows)
    with (out / "resource_usage_samples.csv").open("w", newline="") as f:
        keys = ["elapsed_s", "server_cpu_percent_one_core", "controller_cpu_percent_one_core", "server_rss_bytes", "controller_rss_bytes"]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(resource_rows)

    stream_log = server_results / "stream_log.csv"
    server_summary_file = server_results / "phase8_server_summary.json"
    if not stream_log.is_file(): raise RuntimeError(f"C++ server did not create expected log: {stream_log}")
    with stream_log.open(newline="") as f: rows = list(csv.DictReader(f))
    if not rows:
        try: tail = server_log.read_text(errors="replace")[-3000:]
        except Exception: tail = "<server log unavailable>"
        raise RuntimeError(f"C++ server emitted zero prediction rows. Server log tail:\n{tail}")
    obs_seq = np.asarray([int(r["replay_seq"]) for r in rows], dtype=np.int64)
    obs_src = np.asarray([int(r["source_index"]) for r in rows], dtype=np.int64)
    recv_ns = np.asarray([int(r["recv_ns"]) for r in rows], dtype=np.int64)
    send_ns = np.asarray([int(r["source_send_ns"]) for r in rows], dtype=np.int64)
    infer_us = np.asarray([float(r["inference_us"]) for r in rows], dtype=np.float64)
    total_us = np.asarray([float(r["total_us"]) for r in rows], dtype=np.float64)
    pred = np.asarray([[float(r["vx"]), float(r["vy"])] for r in rows], dtype=np.float64)
    expected_seq = np.arange(args.cycles, dtype=np.int64)
    seq_ok = np.array_equal(obs_seq, expected_seq)
    order_ok = np.array_equal(obs_src, source_order[:len(obs_src)])
    packet_gaps = int(np.count_nonzero(np.diff(obs_seq) != 1)) if len(obs_seq) > 1 else 0
    duplicate_seqs = int(len(obs_seq) - len(np.unique(obs_seq)))
    deadline_us = args.deadline_ms * 1000.0
    deadline_misses = int(np.count_nonzero(total_us > deadline_us))
    recv_interval_all_us = np.diff(recv_ns).astype(np.float64) / 1000.0
    # Exclude decoder reset/seed gaps from steady-state cycle jitter and report
    # those boundary intervals separately instead of mixing two timing regimes.
    reset_starts = set(map(int, segment_starts[1:].tolist()))
    steady_interval_indices = [i - 1 for i in range(1, len(recv_ns)) if i not in reset_starts]
    reset_interval_indices = [i - 1 for i in range(1, len(recv_ns)) if i in reset_starts]
    recv_interval_us = recv_interval_all_us[np.asarray(steady_interval_indices, dtype=np.int64)] if steady_interval_indices else np.asarray([], dtype=np.float64)
    reset_gap_interval_us = recv_interval_all_us[np.asarray(reset_interval_indices, dtype=np.int64)] if reset_interval_indices else np.asarray([], dtype=np.float64)
    sender_df = send_rows
    within_send_intervals = np.asarray([r["inter_send_us"] for r in sender_df if r["segment_start"] == 0], dtype=np.float64)
    send_lateness = np.asarray([r["send_lateness_us"] for r in sender_df if r["segment_start"] == 0], dtype=np.float64)
    stream_period_error = recv_interval_us - (1e6 / args.rate)
    abs_stream_period_error = np.abs(stream_period_error)
    send_period_error = within_send_intervals - (1e6 / args.rate)
    abs_send_period_error = np.abs(send_period_error)
    truth = np.asarray(truth_all[obs_src], dtype=np.float64)
    reference = np.asarray(reference_all[obs_src], dtype=np.float64)
    acc = accuracy_summary(truth, pred)
    ref_delta = pred - reference
    server_summary = json.loads(server_summary_file.read_text()) if server_summary_file.exists() else {}

    resource_cpu = np.asarray([r["server_cpu_percent_one_core"] for r in resource_rows if r["server_cpu_percent_one_core"] is not None], dtype=np.float64)
    rss = np.asarray([r["server_rss_bytes"] for r in resource_rows if r["server_rss_bytes"] is not None], dtype=np.float64)
    summary = {
      "protocol": "phase8 UDP protocol / deployed C++ ONNX Runtime CPU server",
      "benchmark_kind": "paced replay system-load test; repeated held-out trial chains may be included",
      "environment": {"timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S%z"), "platform": platform.platform(),
                      "machine": platform.machine(), "processor": platform.processor(), "python": sys.version,
                      "logical_cpu_count": os.cpu_count(), "rate_hz": args.rate, "deadline_ms": args.deadline_ms,
                      "cycles_requested": args.cycles, "cycles_observed": len(rows),
                      "nominal_duration_s": args.cycles / args.rate, "wall_duration_s_including_resets": t_run1-t_run0,
                      "observed_inferences_per_wall_second": len(rows)/(t_run1-t_run0),
                      "onnx_model": str(model), "server_binary": str(server), "ports": {"neural": args.neural_port, "telemetry": args.telemetry_port}},
      "integrity": {"expected_cycles": args.cycles, "observed_output_rows": len(rows), "sequence_contiguous": seq_ok,
                    "source_order_matches": order_ok, "packet_sequence_gaps": packet_gaps, "duplicate_sequences": duplicate_seqs,
                    "outputs_missing": max(0,args.cycles-len(rows)), "outputs_extra": max(0,len(rows)-args.cycles),
                    "deadline_misses": deadline_misses, "deadline_miss_rate": deadline_misses/len(rows),
                    "deadline_us": deadline_us, "server_summary": server_summary},
      "inference_latency_us": metric_vector(infer_us),
      "send_to_inference_completion_us": metric_vector(total_us),
      "inference_latency_jitter_us": metric_vector(np.abs(np.diff(infer_us))) if len(infer_us)>1 else {},
      "server_completion_period_us_within_segments": metric_vector(recv_interval_us),
      "server_reset_gap_completion_intervals_us": metric_vector(reset_gap_interval_us),
      "server_completion_period_all_intervals_us": metric_vector(recv_interval_all_us),
      "server_period_jitter": {"nominal_period_us": 1e6/args.rate, "steady_state_signed_error_us": metric_vector(stream_period_error),
                                "steady_state_absolute_error_us": metric_vector(abs_stream_period_error),
                                "std_steady_state_period_error_us": float(np.std(stream_period_error, ddof=1)) if len(stream_period_error)>1 else 0.0,
                                "jitter_definition": "within-segment completion interval minus nominal input period; reset/seed gap intervals are separately reported"},
      "sender_pacing": {"within_segment_inter_send_us": metric_vector(within_send_intervals),
                        "send_lateness_vs_schedule_us": metric_vector(send_lateness),
                        "absolute_period_error_us": metric_vector(abs_send_period_error),
                        "std_period_error_us": float(np.std(send_period_error, ddof=1)) if len(send_period_error)>1 else 0.0,
                        "period_definition": "only NRD1 packets within each seeded segment; segment-reset gaps excluded"},
      "resource_usage_samples": {"n_samples": len(resource_rows),
                        "server_cpu_percent_one_core": metric_vector(resource_cpu),
                        "server_rss_bytes": metric_vector(rss),
                        "peak_sampled_server_rss_bytes": int(np.max(rss)) if rss.size else None,
                        "note": "sampled at approximately 1 Hz; not a hardware performance counter"},
      "streamed_subset_accuracy_diagnostic_not_primary_ml_result": acc,
      "cpp_vs_saved_python_reference": {"max_abs_error": float(np.max(np.abs(ref_delta))),
                                         "RMSE": float(np.sqrt(np.mean(ref_delta**2))),
                                         "MAE": float(np.mean(np.abs(ref_delta)))},
      "interpretation_limits": [
        "Stream timing includes same-host UDP send-to-inference-completion latency; it is not a remote network latency measurement.",
        "At 30,000 cycles and 50 Hz, the nominal workload is 10 minutes; reset gaps add a small amount of wall time.",
        "Cyclic replays are used only to sustain runtime load if the contiguous test chains are shorter than the requested run.",
        "Repeated replay rows are not independent ML observations and must not be used to inflate accuracy sample size.",
        "20 ms is the chosen cycle deadline; report observed misses rather than assuming real-time success."
      ]
    }
    (out / "streaming_benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    # Preserve the server output/log under a simple stable top-level location.
    import shutil
    shutil.copy2(stream_log, out / "stream_log.csv")
    if server_summary_file.exists(): shutil.copy2(server_summary_file, out / "cpp_server_summary.json")
    print("\nHEADLESS C++ STREAM BENCHMARK")
    print(f"Expected/observed : {args.cycles} / {len(rows)}")
    print(f"Sequence/order    : {seq_ok} / {order_ok}; gaps={packet_gaps}; duplicates={duplicate_seqs}")
    print(f"Inference P50/P99/P99.9/max: {pct(infer_us,50):.2f} / {pct(infer_us,99):.2f} / {pct(infer_us,99.9):.2f} / {np.max(infer_us):.2f} us")
    print(f"Send-to-completion P50/P99/P99.9/max: {pct(total_us,50):.2f} / {pct(total_us,99):.2f} / {pct(total_us,99.9):.2f} / {np.max(total_us):.2f} us")
    print(f"Deadline misses  : {deadline_misses}/{len(rows)} over {deadline_us:.0f} us")
    print(f"Observed stream  : {len(rows)/(t_run1-t_run0):.3f} inferences/s over {t_run1-t_run0:.2f} s")
    print(f"Saved summary    : {out / 'streaming_benchmark_summary.json'}")
    if not (len(rows) == args.cycles and seq_ok and order_ok and packet_gaps == 0 and duplicate_seqs == 0):
        print("WARNING: integrity checks failed; investigate outputs before using metrics in paper.", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        raise
