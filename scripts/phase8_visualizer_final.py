#!/usr/bin/env python3
"""
PHASE 8 FINAL — INTERACTIVE NEURAL DECODING VISUALIZER

This visualization is intentionally designed as a demonstration:
LEFT  = intuitive 2-D cursor workspace
RIGHT = live neural stream + true/predicted kinematics + decoder pipeline

The trajectory is relative to the START of the current replay segment and
uses integrated velocity because the Phase-8 deployment package contains
true velocity rather than absolute cursor position.

Controls
--------
SPACE : pause/resume display (network ingestion continues)
F11   : fullscreen/windowed
C     : recenter
1     : auto-frame
+/-   : zoom
R     : reset current visual state
T     : toggle true trail
D     : toggle decoded trail
E     : toggle error vector
N     : toggle neural panel
K     : toggle kinematic graph
P     : toggle pipeline panel
ESC   : exit
"""

from __future__ import annotations

import argparse
import math
import socket
import struct
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame

from phase8_protocol import (
    is_done,
    is_reset,
    unpack_neural,
    unpack_pred,
    unpack_truth,
)

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

DT = 0.02
RATE_HZ = 50.0
DEADLINE_US = 20_000.0
CHANNELS = 21

# ---------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------
BG = (6, 9, 16)
PANEL = (11, 16, 26)
PANEL_2 = (15, 22, 34)
BORDER = (46, 63, 89)
GRID = (27, 40, 58)
GRID_MAJOR = (51, 70, 98)

WHITE = (242, 247, 253)
MUTED = (136, 154, 181)

TRUE = (69, 226, 255)
PRED = (255, 166, 73)
GOOD = (91, 242, 153)
WARN = (255, 205, 77)
BAD = (255, 84, 103)
PURPLE = (179, 129, 255)
CYAN = TRUE

NEURAL_LOW = (8, 22, 55)
NEURAL_MID = (38, 92, 194)
NEURAL_HIGH = (255, 190, 48)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def fmt_ms(us):
    return f"{us / 1000.0:.2f} ms"


def corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 5:
        return np.nan

    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))

    return float(np.sum(a * b) / den) if den > 1e-12 else np.nan


def r2_score(y, p):
    if len(y) < 5:
        return np.nan

    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)

    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)

    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan


def font(size, bold=False):
    return pygame.font.SysFont("DejaVu Sans", size, bold=bold)


def draw_text(surface, value, x, y, f, color=WHITE):
    surface.blit(
        f.render(str(value), True, color),
        (int(x), int(y)),
    )


def rounded_panel(surface, rect, fill=PANEL):
    pygame.draw.rect(
        surface,
        fill,
        rect,
        border_radius=16,
    )

    pygame.draw.rect(
        surface,
        BORDER,
        rect,
        width=1,
        border_radius=16,
    )


def glow_dot(surface, pos, color, radius=10):
    x, y = int(pos[0]), int(pos[1])

    for rr, alpha in (
        (30, 14),
        (23, 24),
        (17, 44),
        (12, 70),
    ):
        g = pygame.Surface(
            (rr * 2 + 2, rr * 2 + 2),
            pygame.SRCALPHA,
        )

        pygame.draw.circle(
            g,
            (*color, alpha),
            (rr + 1, rr + 1),
            rr,
        )

        surface.blit(
            g,
            (x - rr - 1, y - rr - 1),
        )

    pygame.draw.circle(
        surface,
        color,
        (x, y),
        radius,
    )

    pygame.draw.circle(
        surface,
        WHITE,
        (x, y),
        radius,
        2,
    )


def draw_fading_trail(surface, points, color):
    points = list(points)

    if len(points) < 2:
        return

    n = len(points)

    for i in range(1, n):
        age = 1.0 - i / max(1, n - 1)

        alpha = max(
            0.18,
            1.0 - age * 0.82,
        )

        c = tuple(
            int(v * alpha)
            for v in color
        )

        width = (
            1
            if age > 0.72
            else (2 if age > 0.35 else 5)
        )

        pygame.draw.line(
            surface,
            c,
            points[i - 1],
            points[i],
            width,
        )


def draw_arrow(surface, start, end, color, width=4):
    pygame.draw.line(
        surface,
        color,
        start,
        end,
        width,
    )

    dx = end[0] - start[0]
    dy = end[1] - start[1]

    length = math.hypot(dx, dy)

    if length < 4:
        return

    ux = dx / length
    uy = dy / length

    left = (
        end[0] - ux * 14 + uy * 7,
        end[1] - uy * 14 - ux * 7,
    )

    right = (
        end[0] - ux * 14 - uy * 7,
        end[1] - uy * 14 + ux * 7,
    )

    pygame.draw.polygon(
        surface,
        color,
        [end, left, right],
    )


def draw_neural_heatmap(surface, rect, history, f_h, f_tiny):
    rounded_panel(surface, rect)

    draw_text(
        surface,
        "NEURAL STREAM",
        rect.left + 18,
        rect.top + 14,
        f_h,
    )

    draw_text(
        surface,
        "21 channels  •  recent activity waterfall  •  newest → right",
        rect.left + 18,
        rect.top + 43,
        f_tiny,
        MUTED,
    )

    plot = pygame.Rect(
        rect.left + 58,
        rect.top + 70,
        rect.width - 76,
        rect.height - 92,
    )

    # Channel guide lines and labels.
    for ch in range(CHANNELS):

        yy = plot.top + int(
            ch * plot.height / CHANNELS
        )

        pygame.draw.line(
            surface,
            GRID,
            (plot.left, yy),
            (plot.right, yy),
            1,
        )

        draw_text(
            surface,
            f"{ch + 1:02d}",
            rect.left + 18,
            yy - 5,
            f_tiny,
            MUTED,
        )

    if not history:

        draw_text(
            surface,
            "WAITING FOR NEURAL STREAM…",
            plot.centerx - 110,
            plot.centery,
            f_tiny,
            MUTED,
        )

        return

    data = np.asarray(history, dtype=np.float64).T

    lo = float(
        np.percentile(data, 5)
    )

    hi = float(
        np.percentile(data, 97)
    )

    scale = max(
        hi - lo,
        1e-6,
    )

    norm = np.clip(
        (data - lo) / scale,
        0.0,
        1.0,
    )

    cols = norm.shape[1]

    cw = plot.width / max(
        1,
        cols,
    )

    ch_h = plot.height / CHANNELS

    for ch in range(CHANNELS):

        for t in range(cols):

            q = float(
                norm[ch, t]
            )

            if q < 0.55:

                z = q / 0.55

                color = (
                    int(
                        NEURAL_LOW[0]
                        + (
                            NEURAL_MID[0]
                            - NEURAL_LOW[0]
                        ) * z
                    ),
                    int(
                        NEURAL_LOW[1]
                        + (
                            NEURAL_MID[1]
                            - NEURAL_LOW[1]
                        ) * z
                    ),
                    int(
                        NEURAL_LOW[2]
                        + (
                            NEURAL_MID[2]
                            - NEURAL_LOW[2]
                        ) * z
                    ),
                )

            else:

                z = (q - 0.55) / 0.45

                color = (
                    int(
                        NEURAL_MID[0]
                        + (
                            NEURAL_HIGH[0]
                            - NEURAL_MID[0]
                        ) * z
                    ),
                    int(
                        NEURAL_MID[1]
                        + (
                            NEURAL_HIGH[1]
                            - NEURAL_MID[1]
                        ) * z
                    ),
                    int(
                        NEURAL_MID[2]
                        + (
                            NEURAL_HIGH[2]
                            - NEURAL_MID[2]
                        ) * z
                    ),
                )

            x = int(
                plot.left
                + t * cw
            )

            y = int(
                plot.top
                + ch * ch_h
            )

            pygame.draw.rect(
                surface,
                color,
                (
                    x,
                    y,
                    max(1, int(cw) + 1),
                    max(2, int(ch_h) - 1),
                ),
            )

    current = np.asarray(
        history[-1],
        dtype=np.float64,
    )

    active_threshold = float(
        np.percentile(
            current,
            70,
        )
    )

    active = int(
        np.count_nonzero(
            current > active_threshold
        )
    )

    draw_text(
        surface,
        f"ACTIVE {active:02d}/{CHANNELS}",
        rect.right - 146,
        rect.top + 16,
        f_tiny,
        GOOD,
    )


def draw_kinematic_chart(surface, rect, true_stream, pred_stream, f_h, f_tiny):
    rounded_panel(surface, rect)

    draw_text(
        surface,
        "KINEMATIC STREAM",
        rect.left + 18,
        rect.top + 14,
        f_h,
    )

    draw_text(
        surface,
        "ground truth vs C++ decoded velocity",
        rect.left + 18,
        rect.top + 42,
        f_tiny,
        MUTED,
    )

    plot = pygame.Rect(
        rect.left + 66,
        rect.top + 68,
        rect.width - 84,
        rect.height - 94,
    )

    if len(true_stream) < 2:

        draw_text(
            surface,
            "WAITING FOR KINEMATIC DATA…",
            plot.centerx - 105,
            plot.centery,
            f_tiny,
            MUTED,
        )

        return

    tvx = np.asarray(
        [x[0] for x in list(true_stream)[-375:]],
        dtype=np.float64,
    )

    pvx = np.asarray(
        [x[0] for x in list(pred_stream)[-375:]],
        dtype=np.float64,
    )

    tvy = np.asarray(
        [x[1] for x in list(true_stream)[-375:]],
        dtype=np.float64,
    )

    pvy = np.asarray(
        [x[1] for x in list(pred_stream)[-375:]],
        dtype=np.float64,
    )

    values = np.concatenate(
        [tvx, pvx, tvy, pvy]
    )

    lo = float(
        np.percentile(values, 2)
    )

    hi = float(
        np.percentile(values, 98)
    )

    span = max(
        hi - lo,
        1e-5,
    )

    margin = max(
        span * 0.18,
        1e-4,
    )

    lo -= margin
    hi += margin

    for i in range(5):

        yy = (
            plot.top
            + i * plot.height // 4
        )

        pygame.draw.line(
            surface,
            GRID,
            (plot.left, yy),
            (plot.right, yy),
            1,
        )

        value = (
            hi
            - i * (hi - lo) / 4
        )

        draw_text(
            surface,
            f"{value:+.3f}",
            rect.left + 8,
            yy - 7,
            f_tiny,
            MUTED,
        )

    if lo < 0 < hi:

        yz = plot.bottom - int(
            (0 - lo)
            / (hi - lo)
            * plot.height
        )

        pygame.draw.line(
            surface,
            GRID_MAJOR,
            (plot.left, yz),
            (plot.right, yz),
            1,
        )

    traces = [
        ("TRUE VX", tvx, TRUE),
        ("DEC VX", pvx, PRED),
        ("TRUE VY", tvy, GOOD),
        ("DEC VY", pvy, PRED),
    ]

    for name, values, color in traces:

        if len(values) < 2:
            continue

        values = np.asarray(
            values,
            dtype=np.float64,
        )

        xs = np.linspace(
            plot.left,
            plot.right,
            len(values),
        )

        ys = (
            plot.bottom
            - (
                values - lo
            )
            / (hi - lo)
            * plot.height
        )

        points = list(
            zip(
                xs.astype(int),
                ys.astype(int),
            )
        )

        pygame.draw.lines(
            surface,
            color,
            False,
            points,
            3,
        )

        pygame.draw.circle(
            surface,
            color,
            points[-1],
            4,
        )

    # Legend
    lx = rect.right - 248
    ly = rect.top + 12

    legend = [
        ("TRUE VX", TRUE),
        ("DEC VX", PRED),
        ("TRUE VY", GOOD),
        ("DEC VY", PRED),
    ]

    for i, (name, color) in enumerate(legend):

        row = i // 2
        col = i % 2

        xx = lx + col * 116
        yy = ly + row * 20

        pygame.draw.line(
            surface,
            color,
            (xx, yy + 7),
            (xx + 18, yy + 7),
            3,
        )

        draw_text(
            surface,
            name,
            xx + 23,
            yy,
            f_tiny,
            color,
        )


def pipeline_box(surface, rect, title, value, subtitle, color, f_title, f_value, f_tiny):
    rounded_panel(
        surface,
        rect,
        PANEL_2,
    )

    pygame.draw.rect(
        surface,
        color,
        (
            rect.left,
            rect.top,
            5,
            rect.height,
        ),
        border_radius=5,
    )

    draw_text(
        surface,
        title,
        rect.left + 15,
        rect.top + 12,
        f_title,
    )

    draw_text(
        surface,
        value,
        rect.left + 15,
        rect.top + 39,
        f_value,
        color,
    )

    draw_text(
        surface,
        subtitle,
        rect.left + 15,
        rect.bottom - 25,
        f_tiny,
        MUTED,
    )


def draw_cursor(surface, pos, color, label, f_small):
    glow_dot(
        surface,
        pos,
        color,
        11,
    )

    draw_text(
        surface,
        label,
        pos[0] + 18,
        pos[1] - 30,
        f_small,
        color,
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--truth-port",
        type=int,
        default=5007,
    )

    ap.add_argument(
        "--pred-port",
        type=int,
        default=5006,
    )

    ap.add_argument(
        "--neural-port",
        type=int,
        default=5008,
    )

    ap.add_argument(
        "--video",
        type=Path,
        default=Path(
            "results/phase8/phase8_neural_stream_demo.mp4"
        ),
    )

    ap.add_argument(
        "--record",
        action="store_true",
    )

    ap.add_argument(
        "--fullscreen",
        action="store_true",
    )

    ap.add_argument(
        "--auto-exit",
        type=float,
        default=3.0,
    )

    args = ap.parse_args()

    # --------------------------------------------------------------
    # UDP
    # --------------------------------------------------------------
    sockets = {}

    for name, port in (
        ("truth", args.truth_port),
        ("pred", args.pred_port),
        ("neural", args.neural_port),
    ):

        sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM,
        )

        sock.bind(
            ("127.0.0.1", port)
        )

        sock.setblocking(False)

        sockets[name] = sock

    Path(
        "results/phase8"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    # Readiness flag for the launcher.
    Path(
        "results/phase8/visualizer_ready.flag"
    ).write_text(
        "READY\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------------
    # Pygame
    # --------------------------------------------------------------
    pygame.init()

    fullscreen = bool(
        args.fullscreen
    )

    if fullscreen:

        screen = pygame.display.set_mode(
            (0, 0),
            pygame.FULLSCREEN,
        )

    else:

        screen = pygame.display.set_mode(
            (1720, 980),
            pygame.RESIZABLE,
        )

    pygame.display.set_caption(
        "Real-Time Neural Decoder — Phase 8"
    )

    clock = pygame.time.Clock()

    F = {
        "title": font(40, True),
        "h1": font(24, True),
        "h2": font(19, True),
        "metric": font(30, True),
        "metric_big": font(42, True),
        "body": font(17),
        "small": font(14),
        "tiny": font(12),
    }

    # --------------------------------------------------------------
    # State
    # --------------------------------------------------------------
    truth_by_seq = {}
    pred_by_seq = {}

    true_stream = deque(
        maxlen=500
    )

    pred_stream = deque(
        maxlen=500
    )

    neural_history = deque(
        maxlen=200
    )

    latency = deque(
        maxlen=3000
    )

    true_position = np.zeros(
        2,
        dtype=np.float64,
    )

    pred_position = np.zeros(
        2,
        dtype=np.float64,
    )

    true_positions = deque(
        maxlen=450
    )

    pred_positions = deque(
        maxlen=450
    )

    packets = 0
    drops = 0
    duplicate = 0
    last_seq = None

    matched = 0

    segment_number = 1
    segment_samples = 0

    done_truth = False
    done_pred = False
    done_time = None

    paused = False

    show_true = True
    show_decoded = True
    show_error = True
    show_neural = True
    show_kinematic = True
    show_pipeline = True

    camera_center = np.zeros(
        2,
        dtype=np.float64,
    )

    camera_span = 1.0
    manual_zoom = 1.0

    video = None

    def reset_segment():

        nonlocal true_position
        nonlocal pred_position
        nonlocal segment_samples
        nonlocal camera_center
        nonlocal camera_span
        nonlocal matched

        true_position = np.zeros(
            2,
            dtype=np.float64,
        )

        pred_position = np.zeros(
            2,
            dtype=np.float64,
        )

        true_positions.clear()
        pred_positions.clear()

        true_stream.clear()
        pred_stream.clear()

        truth_by_seq.clear()
        pred_by_seq.clear()

        segment_samples = 0

        camera_center = np.zeros(
            2,
            dtype=np.float64,
        )

        camera_span = 1.0

        matched = 0

    def open_video():

        nonlocal video

        if (
            not args.record
            or not CV2_AVAILABLE
            or video is not None
        ):
            return

        try:

            args.video.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            candidate = cv2.VideoWriter(
                str(args.video),
                fourcc,
                30.0,
                (
                    screen.get_width(),
                    screen.get_height(),
                ),
            )

            if candidate.isOpened():
                video = candidate
            else:
                candidate.release()

        except Exception as exc:

            print(
                f"[visualizer] video unavailable: {exc}",
                file=sys.stderr,
                flush=True,
            )

    open_video()

    # --------------------------------------------------------------
    # Main loop
    # --------------------------------------------------------------
    running = True

    while running:

        clock.tick(60)

        # ----------------------------------------------------------
        # Events
        # ----------------------------------------------------------
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False

                elif event.key == pygame.K_SPACE:

                    paused = not paused

                elif event.key == pygame.K_F11:

                    fullscreen = not fullscreen

                    if fullscreen:

                        screen = pygame.display.set_mode(
                            (0, 0),
                            pygame.FULLSCREEN,
                        )

                    else:

                        screen = pygame.display.set_mode(
                            (1720, 980),
                            pygame.RESIZABLE,
                        )

                    if video is not None:
                        video.release()
                        video = None

                    open_video()

                elif event.key == pygame.K_t:

                    show_true = not show_true

                elif event.key == pygame.K_d:

                    show_decoded = not show_decoded

                elif event.key == pygame.K_e:

                    show_error = not show_error

                elif event.key == pygame.K_n:

                    show_neural = not show_neural

                elif event.key == pygame.K_k:

                    show_kinematic = not show_kinematic

                elif event.key == pygame.K_p:

                    show_pipeline = not show_pipeline

                elif event.key == pygame.K_c:

                    camera_center = (
                        true_position
                        + pred_position
                    ) / 2.0

                    manual_zoom = 1.0

                elif event.key == pygame.K_1:

                    manual_zoom = 1.0

                elif event.key in (
                    pygame.K_EQUALS,
                    pygame.K_PLUS,
                ):

                    manual_zoom = min(
                        5.0,
                        manual_zoom * 1.20,
                    )

                elif event.key in (
                    pygame.K_MINUS,
                    pygame.K_UNDERSCORE,
                ):

                    manual_zoom = max(
                        0.20,
                        manual_zoom / 1.20,
                    )

                elif event.key == pygame.K_r:

                    reset_segment()

        # ----------------------------------------------------------
        # Receive packets.
        # Canonical segment reset = TRUTH RSET only.
        # Sender emits the same RSET to multiple visualization paths;
        # using truth as the canonical event prevents double-reset.
        # ----------------------------------------------------------
        for stream_name, sock in sockets.items():

            while True:

                try:
                    data, _ = sock.recvfrom(
                        65535
                    )

                except BlockingIOError:
                    break

                try:

                    if is_reset(data):

                        if stream_name == "truth":

                            segment_number += 1
                            reset_segment()

                        continue

                    if is_done(data):

                        if stream_name == "truth":
                            done_truth = True

                        elif stream_name == "pred":
                            done_pred = True

                        continue

                    if stream_name == "truth":

                        (
                            seq,
                            source_idx,
                            send_ns,
                            vx,
                            vy,
                        ) = unpack_truth(
                            data
                        )

                        truth_by_seq[seq] = (
                            source_idx,
                            float(vx),
                            float(vy),
                            send_ns,
                        )

                    elif stream_name == "pred":

                        (
                            seq,
                            source_idx,
                            source_send_ns,
                            recv_ns,
                            infer_us,
                            total_us,
                            vx,
                            vy,
                        ) = unpack_pred(
                            data
                        )

                        pred_by_seq[seq] = (
                            source_idx,
                            float(vx),
                            float(vy),
                            float(infer_us),
                            float(total_us),
                        )

                        latency.append(
                            float(total_us)
                        )

                        packets += 1

                        if (
                            last_seq is not None
                            and seq == last_seq
                        ):
                            duplicate += 1

                        if (
                            last_seq is not None
                            and seq > last_seq + 1
                        ):
                            drops += (
                                seq
                                - last_seq
                                - 1
                            )

                        last_seq = seq

                    elif stream_name == "neural":

                        (
                            seq,
                            source_idx,
                            send_ns,
                            counts,
                        ) = unpack_neural(
                            data
                        )

                        neural = np.log1p(
                            np.maximum(
                                counts.astype(
                                    np.float64
                                ),
                                0.0,
                            )
                        )

                        neural_history.append(
                            neural
                        )

                except (
                    ValueError,
                    struct.error,
                ) as exc:

                    print(
                        f"[visualizer] packet error "
                        f"{stream_name}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

        # ----------------------------------------------------------
        # Match and optionally update display state.
        # Network ingestion is continuous even during pause.
        # ----------------------------------------------------------
        if not paused:

            common = sorted(
                set(truth_by_seq)
                .intersection(pred_by_seq)
            )

            for seq in common:

                (
                    true_src,
                    tvx,
                    tvy,
                    _,
                ) = truth_by_seq[seq]

                (
                    pred_src,
                    pvx,
                    pvy,
                    infer_us,
                    total_us,
                ) = pred_by_seq[seq]

                true_v = np.asarray(
                    [tvx, tvy],
                    dtype=np.float64,
                )

                pred_v = np.asarray(
                    [pvx, pvy],
                    dtype=np.float64,
                )

                true_position += (
                    true_v
                    * DT
                )

                pred_position += (
                    pred_v
                    * DT
                )

                true_position_history = true_positions
                pred_position_history = pred_positions

                true_position_history.append(
                    true_position.copy()
                )

                pred_position_history.append(
                    pred_position.copy()
                )

                true_stream.append(
                    (
                        tvx,
                        tvy,
                    )
                )

                pred_stream.append(
                    (
                        pvx,
                        pvy,
                    )
                )

                matched += 1
                segment_samples += 1

                truth_by_seq.pop(
                    seq,
                    None,
                )

                pred_by_seq.pop(
                    seq,
                    None,
                )

        # ----------------------------------------------------------
        # Auto frame current segment.
        # ----------------------------------------------------------
        if len(true_positions) > 1:

            true_arr = np.asarray(
                true_positions
            )

            pred_arr = np.asarray(
                pred_positions
            )

            combined = np.vstack(
                [
                    true_arr,
                    pred_arr,
                ]
            )

            lo = np.percentile(
                combined,
                5,
                axis=0,
            )

            hi = np.percentile(
                combined,
                95,
                axis=0,
            )

            target_center = (
                true_position
                + pred_position
            ) / 2.0

            occupied = float(
                np.max(
                    hi - lo
                )
            )

            # Critical design choice:
            # use occupied movement as the frame scale.
            target_span = max(
                occupied * 1.55,
                0.12,
            )

            camera_center = (
                0.88 * camera_center
                + 0.12 * target_center
            )

            camera_span = (
                0.88 * camera_span
                + 0.12 * target_span
            )

        # ----------------------------------------------------------
        # Metrics
        # ----------------------------------------------------------
        if len(true_stream) >= 5:

            tv = np.asarray(
                list(true_stream)
            )

            pv = np.asarray(
                list(pred_stream)
            )

            live_r = float(
                np.nanmean(
                    [
                        corr(tv[:, 0], pv[:, 0]),
                        corr(tv[:, 1], pv[:, 1]),
                    ]
                )
            )

            live_r2 = float(
                r2_score(
                    tv,
                    pv,
                )
            )

            live_rmse = float(
                np.sqrt(
                    np.mean(
                        (tv - pv) ** 2
                    )
                )
            )

        else:

            live_r = np.nan
            live_r2 = np.nan
            live_rmse = np.nan

        if len(latency):

            p50 = float(
                np.percentile(
                    latency,
                    50,
                )
            )

            p95 = float(
                np.percentile(
                    latency,
                    95,
                )
            )

            p99 = float(
                np.percentile(
                    latency,
                    99,
                )
            )

            lat_max = float(
                np.max(latency)
            )

        else:

            p50 = p95 = p99 = lat_max = 0.0

        # ----------------------------------------------------------
        # Layout
        # ----------------------------------------------------------
        sw, sh = screen.get_size()

        screen.fill(BG)

        # Header
        pygame.draw.rect(
            screen,
            (9, 13, 21),
            (0, 0, sw, 90),
        )

        pygame.draw.line(
            screen,
            BORDER,
            (0, 89),
            (sw, 89),
            1,
        )

        draw_text(
            screen,
            "REAL-TIME NEURAL DECODER",
            30,
            16,
            F["title"],
        )

        draw_text(
            screen,
            "TCN-V1  •  DANDI 000404  •  MONKEY J / SESSION 3",
            33,
            61,
            F["small"],
            MUTED,
        )

        status = (
            "● LIVE STREAMING"
            if packets
            else "○ WAITING FOR STREAM"
        )

        draw_text(
            screen,
            status,
            sw - 292,
            19,
            F["h1"],
            GOOD if packets else WARN,
        )

        draw_text(
            screen,
            "50 Hz  •  20 ms real-time budget  •  software-in-the-loop",
            sw - 520,
            58,
            F["small"],
            MUTED,
        )

        # Main areas
        margin = 25
        top = 108
        bottom = sh - 56
        gap = 20

        left_width = int(
            sw * 0.58
        )

        arena = pygame.Rect(
            margin,
            top,
            left_width - margin,
            bottom - top,
        )

        right_x = arena.right + gap
        right_w = (
            sw
            - right_x
            - margin
        )

        # ----------------------------------------------------------
        # LEFT: cursor workspace
        # ----------------------------------------------------------
        rounded_panel(
            screen,
            arena,
        )

        inner = arena.inflate(
            -48,
            -92,
        )

        # Axes / grid.
        for i in range(1, 9):

            x = (
                inner.left
                + i * inner.width // 9
            )

            pygame.draw.line(
                screen,
                GRID,
                (x, inner.top),
                (x, inner.bottom),
                1,
            )

        for i in range(1, 7):

            y = (
                inner.top
                + i * inner.height // 7
            )

            pygame.draw.line(
                screen,
                GRID,
                (inner.left, y),
                (inner.right, y),
                1,
            )

        cx = inner.centerx
        cy = inner.centery

        pygame.draw.line(
            screen,
            GRID_MAJOR,
            (inner.left, cy),
            (inner.right, cy),
            2,
        )

        pygame.draw.line(
            screen,
            GRID_MAJOR,
            (cx, inner.top),
            (cx, inner.bottom),
            2,
        )

        effective_span = max(
            camera_span
            / manual_zoom,
            0.02,
        )

        def to_screen(pos):

            pos = np.asarray(
                pos,
                dtype=np.float64,
            )

            x = (
                cx
                + (
                    pos[0]
                    - camera_center[0]
                )
                / effective_span
                * inner.width
                * 0.78
            )

            y = (
                cy
                - (
                    pos[1]
                    - camera_center[1]
                )
                / effective_span
                * inner.height
                * 0.78
            )

            return int(x), int(y)

        # Origin
        origin_sc = to_screen(
            np.zeros(2)
        )

        pygame.draw.circle(
            screen,
            PURPLE,
            origin_sc,
            18,
            2,
        )

        pygame.draw.line(
            screen,
            PURPLE,
            (
                origin_sc[0] - 27,
                origin_sc[1],
            ),
            (
                origin_sc[0] + 27,
                origin_sc[1],
            ),
            2,
        )

        pygame.draw.line(
            screen,
            PURPLE,
            (
                origin_sc[0],
                origin_sc[1] - 27,
            ),
            (
                origin_sc[0],
                origin_sc[1] + 27,
            ),
            2,
        )

        draw_text(
            screen,
            "⊕ START / ORIGIN",
            origin_sc[0] + 22,
            origin_sc[1] + 7,
            F["small"],
            PURPLE,
        )

        # Trajectory
        if show_true and len(true_positions) >= 2:

            draw_fading_trail(
                screen,
                [
                    to_screen(p)
                    for p in true_positions
                ],
                TRUE,
            )

        if show_decoded and len(pred_positions) >= 2:

            draw_fading_trail(
                screen,
                [
                    to_screen(p)
                    for p in pred_positions
                ],
                PRED,
            )

        true_sc = to_screen(
            true_position
        )

        pred_sc = to_screen(
            pred_position
        )

        if packets:

            if show_error:

                draw_arrow(
                    screen,
                    true_sc,
                    pred_sc,
                    BAD,
                    4,
                )

                error_cm = float(
                    np.linalg.norm(
                        true_position
                        - pred_position
                    )
                )

                midpoint = (
                    (
                        true_sc[0]
                        + pred_sc[0]
                    ) // 2,
                    (
                        true_sc[1]
                        + pred_sc[1]
                    ) // 2,
                )

                draw_text(
                    screen,
                    f"error {error_cm:.3f} cm",
                    midpoint[0] + 12,
                    midpoint[1] - 18,
                    F["small"],
                    BAD,
                )

            if show_true:

                draw_cursor(
                    screen,
                    true_sc,
                    TRUE,
                    "TRUE CURSOR",
                    F["small"],
                )

            if show_decoded:

                draw_cursor(
                    screen,
                    pred_sc,
                    PRED,
                    "DECODED CURSOR",
                    F["small"],
                )

            # Direction vectors
            if true_stream:

                tv = np.asarray(
                    true_stream[-1]
                )

                pv = np.asarray(
                    pred_stream[-1]
                )

                vector_scale = (
                    0.25
                    * min(
                        inner.width,
                        inner.height,
                    )
                    / max(
                        effective_span,
                        1e-6,
                    )
                    / RATE_HZ
                )

                if show_true:

                    end_true = (
                        true_sc[0]
                        + int(
                            tv[0]
                            * vector_scale
                        ),
                        true_sc[1]
                        - int(
                            tv[1]
                            * vector_scale
                        ),
                    )

                    draw_arrow(
                        screen,
                        true_sc,
                        end_true,
                        TRUE,
                        3,
                    )

                if show_decoded:

                    end_pred = (
                        pred_sc[0]
                        + int(
                            pv[0]
                            * vector_scale
                        ),
                        pred_sc[1]
                        - int(
                            pv[1]
                            * vector_scale
                        ),
                    )

                    draw_arrow(
                        screen,
                        pred_sc,
                        end_pred,
                        PRED,
                        3,
                    )

        # Arena header
        draw_text(
            screen,
            "2-D CURSOR WORKSPACE",
            arena.left + 20,
            arena.top + 15,
            F["h1"],
        )

        draw_text(
            screen,
            "relative segment coordinates • auto-framed",
            arena.left + 22,
            arena.top + 48,
            F["small"],
            MUTED,
        )

        # Legend
        legend_y = arena.top + 25

        pygame.draw.line(
            screen,
            TRUE,
            (
                arena.right - 265,
                legend_y,
            ),
            (
                arena.right - 225,
                legend_y,
            ),
            5,
        )

        draw_text(
            screen,
            "TRUE",
            arena.right - 215,
            arena.top + 13,
            F["small"],
            TRUE,
        )

        pygame.draw.line(
            screen,
            PRED,
            (
                arena.right - 140,
                legend_y,
            ),
            (
                arena.right - 100,
                legend_y,
            ),
            5,
        )

        draw_text(
            screen,
            "DECODED",
            arena.right - 90,
            arena.top + 13,
            F["small"],
            PRED,
        )

        # Bottom cursor readout.
        readout = pygame.Rect(
            arena.left + 18,
            arena.bottom - 68,
            arena.width - 36,
            46,
        )

        pygame.draw.rect(
            screen,
            PANEL_2,
            readout,
            border_radius=10,
        )

        draw_text(
            screen,
            f"TRUE  X {true_position[0]:+.3f}  Y {true_position[1]:+.3f} cm",
            readout.left + 16,
            readout.top + 13,
            F["small"],
            TRUE,
        )

        draw_text(
            screen,
            f"DECODED  X {pred_position[0]:+.3f}  Y {pred_position[1]:+.3f} cm",
            readout.left + 260,
            readout.top + 13,
            F["small"],
            PRED,
        )

        # ----------------------------------------------------------
        # RIGHT
        # ----------------------------------------------------------
        right_y = top

        neural_h = int(
            (bottom - top)
            * (
                0.32
                if (
                    show_kinematic
                    or show_pipeline
                )
                else 0.75
            )
        )

        if show_neural:

            neural_rect = pygame.Rect(
                right_x,
                right_y,
                right_w,
                neural_h,
            )

            draw_neural_heatmap(
                screen,
                neural_rect,
                neural_history,
                F["h2"],
                F["tiny"],
            )

            right_y = neural_rect.bottom + 14

        if show_kinematic:

            kin_h = int(
                (bottom - top)
                * (
                    0.26
                    if show_pipeline
                    else 0.47
                )
            )

            kin_rect = pygame.Rect(
                right_x,
                right_y,
                right_w,
                kin_h,
            )

            draw_kinematic_chart(
                screen,
                kin_rect,
                true_stream,
                pred_stream,
                F["h2"],
                F["tiny"],
            )

            right_y = (
                kin_rect.bottom
                + 14
            )

        if show_pipeline:

            pipe_rect = pygame.Rect(
                right_x,
                right_y,
                right_w,
                max(
                    150,
                    bottom - right_y,
                ),
            )

            rounded_panel(
                screen,
                pipe_rect,
            )

            draw_text(
                screen,
                "DECODER PIPELINE",
                pipe_rect.left + 18,
                pipe_rect.top + 14,
                F["h2"],
            )

            draw_text(
                screen,
                "live software path",
                pipe_rect.left + 18,
                pipe_rect.top + 42,
                F["tiny"],
                MUTED,
            )

            box_y = pipe_rect.top + 72
            gap_x = 13

            n = 4
            available = (
                pipe_rect.width
                - 32
                - gap_x * (n - 1)
            )

            box_w = available // n
            box_h = min(
                95,
                pipe_rect.height - 125,
            )

            boxes = [
                (
                    "NEURAL",
                    "21 CH",
                    "50 Hz spike stream",
                    PURPLE,
                ),
                (
                    "CONTEXT",
                    "64 × 21",
                    "1.28 s causal window",
                    CYAN,
                ),
                (
                    "TCN-V1",
                    "ONLINE",
                    "C++ / ONNX Runtime",
                    PRED,
                ),
                (
                    "OUTPUT",
                    "[vx, vy]",
                    "decoded velocity",
                    GOOD,
                ),
            ]

            for i, (title, value, subtitle, color) in enumerate(boxes):

                bx = (
                    pipe_rect.left
                    + 16
                    + i * (
                        box_w
                        + gap_x
                    )
                )

                br = pygame.Rect(
                    bx,
                    box_y,
                    box_w,
                    box_h,
                )

                pipeline_box(
                    screen,
                    br,
                    title,
                    value,
                    subtitle,
                    color,
                    F["small"],
                    F["h2"],
                    F["tiny"],
                )

                if i < n - 1:

                    ax = br.right + 2
                    ay = br.centery

                    pygame.draw.line(
                        screen,
                        BORDER,
                        (ax, ay),
                        (
                            ax + gap_x - 4,
                            ay,
                        ),
                        3,
                    )

                    pygame.draw.polygon(
                        screen,
                        BORDER,
                        [
                            (
                                ax + gap_x - 4,
                                ay,
                            ),
                            (
                                ax + gap_x - 10,
                                ay - 5,
                            ),
                            (
                                ax + gap_x - 10,
                                ay + 5,
                            ),
                        ],
                    )

            # Quality and latency
            qy = pipe_rect.bottom - 39

            quality = (
                "r —   R² —   RMSE —"
                if not np.isfinite(live_r2)
                else (
                    f"r {live_r:.4f}   "
                    f"R² {live_r2:.4f}   "
                    f"RMSE {live_rmse:.5f} cm/s"
                )
            )

            draw_text(
                screen,
                quality,
                pipe_rect.left + 18,
                qy,
                F["small"],
                GOOD
                if np.isfinite(live_r2)
                and live_r2 >= 0.8
                else MUTED,
            )

            draw_text(
                screen,
                (
                    f"P50 {fmt_ms(p50)}   "
                    f"P99 {fmt_ms(p99)}   "
                    f"MAX {fmt_ms(lat_max)}"
                ),
                pipe_rect.right - 325,
                qy,
                F["small"],
                CYAN,
            )

        # ----------------------------------------------------------
        # Bottom status bar
        # ----------------------------------------------------------
        footer_y = sh - 39

        pygame.draw.line(
            screen,
            BORDER,
            (margin, footer_y - 14),
            (sw - margin, footer_y - 14),
            1,
        )

        draw_text(
            screen,
            (
                f"SEGMENT {segment_number:02d}   "
                f"{segment_samples / RATE_HZ:05.2f} s   "
                f"PACKETS {packets:04d}   "
                f"DROPS {drops:03d}"
            ),
            margin,
            footer_y,
            F["small"],
            GOOD if drops == 0 else BAD,
        )

        control = (
            "SPACE Pause   C Center   +/- Zoom   "
            "T/D Trails   N Neural   K Graph   F11 Fullscreen"
        )

        draw_text(
            screen,
            control,
            sw - 570,
            footer_y + 1,
            F["tiny"],
            MUTED,
        )

        if paused:

            badge = pygame.Rect(
                sw // 2 - 185,
                96,
                370,
                38,
            )

            pygame.draw.rect(
                screen,
                (61, 45, 20),
                badge,
                border_radius=10,
            )

            draw_text(
                screen,
                "DISPLAY PAUSED • NETWORK STILL RUNNING",
                badge.left + 17,
                badge.top + 10,
                F["tiny"],
                WARN,
            )

        pygame.display.flip()

        # ----------------------------------------------------------
        # MP4
        # ----------------------------------------------------------
        if video is not None:

            try:

                frame = pygame.surfarray.array3d(
                    screen
                )

                frame = np.transpose(
                    frame,
                    (1, 0, 2),
                )

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_RGB2BGR,
                )

                video.write(frame)

            except Exception as exc:

                print(
                    f"[visualizer] video frame error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

        # ----------------------------------------------------------
        # Clean finish
        # ----------------------------------------------------------
        if done_truth and done_pred:

            if done_time is None:

                done_time = time.monotonic()

            elif (
                time.monotonic()
                - done_time
                >= args.auto_exit
            ):

                running = False

    for sock in sockets.values():
        sock.close()

    if video is not None:
        video.release()

    Path(
        "results/phase8/visualizer_ready.flag"
    ).unlink(
        missing_ok=True
    )

    pygame.quit()

    print(
        "✓ FINAL VISUALIZATION COMPLETE",
        flush=True,
    )

    if args.record:
        print(
            f"✓ MP4: {args.video}",
            flush=True,
        )


if __name__ == "__main__":
    main()
