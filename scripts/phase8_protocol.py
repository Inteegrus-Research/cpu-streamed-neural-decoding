from __future__ import annotations
import struct
from typing import Tuple
import numpy as np

VERSION = 1
NEURAL_MAGIC = b"NRD1"   # one newest neural sample
SEED_MAGIC = b"SEED"     # exact 64-sample causal context
RESET_MAGIC = b"RSET"    # reset ring buffer / trajectory between trials
TRUTH_MAGIC = b"TRTH"    # visualization-only ground truth
PRED_MAGIC = b"PRED"     # C++ decoded output + timing
DONE_MAGIC = b"DONE"

NEURAL_HEADER = struct.Struct("<4sHHQQQ")       # magic, ver, C, replay_seq, source_idx, send_ns
SEED_HEADER = struct.Struct("<4sHHHHQQQ")       # magic, ver, C, T, reserved, replay_seq, source_idx, send_ns
TRUTH_PACKET = struct.Struct("<4sHHQQQff")       # magic, ver, reserved, replay_seq, source_idx, send_ns, vx, vy
PRED_PACKET = struct.Struct("<4sHHQQQQffff")     # magic, ver, reserved, replay_seq, source_idx, src_ns, recv_ns, infer_us, total_us, vx, vy


def pack_neural(replay_seq: int, source_index: int, send_ns: int, counts: np.ndarray) -> bytes:
    counts = np.asarray(counts, dtype=np.float32).reshape(-1)
    return NEURAL_HEADER.pack(NEURAL_MAGIC, VERSION, counts.size, replay_seq, source_index, send_ns) + counts.tobytes(order="C")


def unpack_neural(data: bytes) -> Tuple[int, int, int, np.ndarray]:
    magic, version, channels, replay_seq, source_index, send_ns = NEURAL_HEADER.unpack_from(data)
    if magic != NEURAL_MAGIC or version != VERSION:
        raise ValueError("invalid neural packet")
    expected = NEURAL_HEADER.size + channels * 4
    if len(data) != expected:
        raise ValueError(f"neural packet size mismatch: {len(data)} != {expected}")
    x = np.frombuffer(data, dtype="<f4", count=channels, offset=NEURAL_HEADER.size).copy()
    return replay_seq, source_index, send_ns, x


def pack_seed(replay_seq: int, source_index: int, send_ns: int, window: np.ndarray) -> bytes:
    window = np.asarray(window, dtype=np.float32)
    if window.ndim != 2:
        raise ValueError("window must be [T,C]")
    T, C = window.shape
    return SEED_HEADER.pack(SEED_MAGIC, VERSION, C, T, 0, replay_seq, source_index, send_ns) + window.tobytes(order="C")


def unpack_seed(data: bytes):
    magic, version, channels, T, _, replay_seq, source_index, send_ns = SEED_HEADER.unpack_from(data)
    if magic != SEED_MAGIC or version != VERSION:
        raise ValueError("invalid seed packet")
    expected = SEED_HEADER.size + channels * T * 4
    if len(data) != expected:
        raise ValueError(f"seed packet size mismatch: {len(data)} != {expected}")
    x = np.frombuffer(data, dtype="<f4", count=channels * T, offset=SEED_HEADER.size).copy()
    return replay_seq, source_index, send_ns, x.reshape(T, channels)


def pack_reset() -> bytes:
    return RESET_MAGIC


def is_reset(data: bytes) -> bool:
    return data == RESET_MAGIC


def pack_truth(replay_seq: int, source_index: int, send_ns: int, vx: float, vy: float) -> bytes:
    return TRUTH_PACKET.pack(TRUTH_MAGIC, VERSION, 0, replay_seq, source_index, send_ns, float(vx), float(vy))


def unpack_truth(data: bytes):
    magic, version, _, replay_seq, source_index, send_ns, vx, vy = TRUTH_PACKET.unpack(data)
    if magic != TRUTH_MAGIC or version != VERSION:
        raise ValueError("invalid truth packet")
    return replay_seq, source_index, send_ns, float(vx), float(vy)


def pack_pred(replay_seq: int, source_index: int, source_send_ns: int, recv_ns: int,
              inference_us: float, total_us: float, vx: float, vy: float) -> bytes:
    return PRED_PACKET.pack(PRED_MAGIC, VERSION, 0, replay_seq, source_index, source_send_ns, recv_ns,
                            float(inference_us), float(total_us), float(vx), float(vy))


def unpack_pred(data: bytes):
    magic, version, _, replay_seq, source_index, source_send_ns, recv_ns, inference_us, total_us, vx, vy = PRED_PACKET.unpack(data)
    if magic != PRED_MAGIC or version != VERSION:
        raise ValueError("invalid prediction packet")
    return replay_seq, source_index, source_send_ns, recv_ns, float(inference_us), float(total_us), float(vx), float(vy)


def pack_done() -> bytes:
    return DONE_MAGIC


def is_done(data: bytes) -> bool:
    return data == DONE_MAGIC
