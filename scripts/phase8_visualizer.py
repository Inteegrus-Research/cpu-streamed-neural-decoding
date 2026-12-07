#!/usr/bin/env python3
from __future__ import annotations

import argparse
import socket
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame

from phase8_protocol import is_done, is_reset, unpack_neural, unpack_pred, unpack_truth

DT = 0.02

# ---------- visual theme ----------
BG      = (5, 8, 14)
PANEL   = (10, 15, 24)
BORDER  = (36, 51, 72)
GRID    = (26, 38, 55)
WHITE   = (236, 242, 250)
MUTED   = (132, 151, 177)
CYAN    = (71, 225, 255)
ORANGE  = (255, 167, 73)
GREEN   = (93, 240, 153)
RED     = (255, 91, 103)
PURPLE  = (174, 126, 255)


def corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 5:
        return np.nan

    a = a - a.mean()
    b = b - b.mean()

    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return np.sum(a * b) / den if den > 1e-12 else np.nan


def r2(y, p):
    if len(y) < 5:
        return np.nan

    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)

    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan


def linear_scale(value, lo, hi):
    if hi == lo:
        return 0.5
    return (value - lo) / (hi - lo)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def text(surface, value, xy, font, color=WHITE):
    surface.blit(font.render(str(value), True, color), xy)


def panel(surface, rect):
    pygame.draw.rect(surface, PANEL, rect, border_radius=18)
    pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=18)


def glow_dot(surface, x, y, color, radius=8):
    for rr, alpha in ((24, 15), (18, 25), (13, 45)):
        glow = pygame.Surface((rr * 2 + 2, rr * 2 + 2), pygame.SRCALPHA)
        pygame.draw.circle(
            glow,
            (*color, alpha),
            (rr + 1, rr + 1),
            rr
        )
        surface.blit(glow, (x - rr - 1, y - rr - 1))

    pygame.draw.circle(surface, color, (x, y), radius)
    pygame.draw.circle(surface, WHITE, (x, y), max(2, radius // 3))


def draw_trail(surface, points, color):
    points = list(points)

    if len(points) < 2:
        return

    n = len(points)

    for i in range(1, n):
        alpha = i / (n - 1)

        c = tuple(
            int(v * (0.20 + 0.80 * alpha))
            for v in color
        )

        width = 1 if alpha < 0.25 else (2 if alpha < 0.7 else 4)

        pygame.draw.line(
            surface,
            c,
            points[i - 1],
            points[i],
            width
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--truth-port", type=int, default=5007)
    parser.add_argument("--pred-port", type=int, default=5006)
    parser.add_argument("--neural-port", type=int, default=5008)

    parser.add_argument(
        "--video",
        type=Path,
        default=Path(
            "results/phase8/phase8_neural_stream_demo.mp4"
        )
    )

    parser.add_argument("--record", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--auto-exit", type=float, default=2.5)

    args = parser.parse_args()

    # ============================================================
    # UDP sockets
    # ============================================================

    sockets = {}

    for name, port in (
        ("truth", args.truth_port),
        ("pred", args.pred_port),
        ("neural", args.neural_port),
    ):

        sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        sock.bind(("127.0.0.1", port))
        sock.setblocking(False)

        sockets[name] = sock

    # ============================================================
    # Pygame
    # ============================================================

    pygame.init()

    flags = (
        pygame.FULLSCREEN
        if args.fullscreen
        else pygame.RESIZABLE
    )

    if args.fullscreen:
        screen = pygame.display.set_mode((0, 0), flags)
    else:
        screen = pygame.display.set_mode(
            (1600, 900),
            flags
        )

    pygame.display.set_caption(
        "Real-Time Neural Decoder — Phase 8"
    )

    tick_start = time.monotonic()
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont(
            "DejaVu Sans", 42, bold=True
        ),
        "h": pygame.font.SysFont(
            "DejaVu Sans", 22, bold=True
        ),
        "metric": pygame.font.SysFont(
            "DejaVu Sans", 36, bold=True
        ),
        "small": pygame.font.SysFont(
            "DejaVu Sans", 18
        ),
        "tiny": pygame.font.SysFont(
            "DejaVu Sans", 14
        ),
    }

    # ============================================================
    # STATE
    # ============================================================

    truth = {}
    predictions = {}

    neural_latest = np.zeros(
        21,
        dtype=np.float32
    )

    neural_history = deque(maxlen=100)

    matched = set()

    true_velocity_history = deque(maxlen=500)
    predicted_velocity_history = deque(maxlen=500)

    true_position_history = deque(maxlen=500)
    predicted_position_history = deque(maxlen=500)

    latency_history = deque(maxlen=3000)

    true_position = np.zeros(2, dtype=np.float64)
    predicted_position = np.zeros(2, dtype=np.float64)

    packet_count = 0
    segment_index = 1
    stream_time = 0.0
    bad_packet_count = 0

    last_seq = None
    duplicate_count = 0

    done_truth = False
    done_pred = False
    done_at = None

    running = True
    fullscreen = args.fullscreen
    paused = False
    show_true = True
    show_decoded = True
    show_neural = True
    show_error = True
    pan_x = 0.0
    pan_y = 0.0

    # Camera
    view_center = np.zeros(2)
    view_span = 30.0

    # MP4
    video = None
    record_accumulator = 0.0

    def to_screen(position, arena):
        pos = np.asarray(position, dtype=np.float64)
        cx = view_center[0] + pan_x
        cy = view_center[1] + pan_y
        sx = arena.centerx + (pos[0] - cx) / view_span * arena.width * 0.88
        sy = arena.centery - (pos[1] - cy) / view_span * arena.height * 0.88
        return int(sx), int(sy)

    # ============================================================
    # Video initialization
    # ============================================================

    def create_video():

        nonlocal video

        if not args.record:
            return

        try:

            import cv2

            args.video.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            video = cv2.VideoWriter(
                str(args.video),
                fourcc,
                30.0,
                (
                    screen.get_width(),
                    screen.get_height(),
                ),
            )

            if not video.isOpened():
                video.release()
                video = None

        except Exception as exc:

            print(
                f"WARNING: MP4 recording unavailable: {exc}"
            )

            video = None

    create_video()

    # ============================================================
    # MAIN LOOP
    # ============================================================

    while running:

        frame_dt = clock.tick(60) / 1000.0
        record_accumulator += frame_dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        screen = pygame.display.set_mode((1600, 900), pygame.RESIZABLE)
                    if video is not None:
                        video.release(); video = None
                    create_video()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    true_position = np.zeros(2, dtype=np.float64)
                    predicted_position = np.zeros(2, dtype=np.float64)
                    true_position_history.clear()
                    predicted_position_history.clear()
                    true_velocity_history.clear()
                    predicted_velocity_history.clear()
                    view_center = np.zeros(2)
                    view_span = 30.0
                    pan_x = 0.0
                    pan_y = 0.0
                elif event.key == pygame.K_c:
                    if true_position_history:
                        view_center = np.asarray(true_position_history[-1], dtype=np.float64)
                    else:
                        view_center = np.zeros(2)
                    view_span = 30.0
                    pan_x = 0.0
                    pan_y = 0.0
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    view_span = max(5.0, view_span * 0.85)
                elif event.key == pygame.K_MINUS:
                    view_span = min(220.0, view_span * 1.15)
                elif event.key == pygame.K_LEFT:
                    pan_x -= 0.15 * view_span
                elif event.key == pygame.K_RIGHT:
                    pan_x += 0.15 * view_span
                elif event.key == pygame.K_UP:
                    pan_y += 0.15 * view_span
                elif event.key == pygame.K_DOWN:
                    pan_y -= 0.15 * view_span
                elif event.key == pygame.K_t:
                    show_true = not show_true
                elif event.key == pygame.K_d:
                    show_decoded = not show_decoded
                elif event.key == pygame.K_n:
                    show_neural = not show_neural
                elif event.key == pygame.K_e:
                    show_error = not show_error

        if not paused:
            for stream_name, sock in sockets.items():
                while True:
                    try:
                        data, _ = sock.recvfrom(65535)
                    except BlockingIOError:
                        break
                    try:
                        if is_reset(data):
                            segment_index += 1
                            matched.clear()
                            true_position = np.zeros(2, dtype=np.float64)
                            predicted_position = np.zeros(2, dtype=np.float64)
                            true_velocity_history.clear()
                            predicted_velocity_history.clear()
                            true_position_history.clear()
                            predicted_position_history.clear()
                            continue

                        if is_done(data):
                            if stream_name == "truth":
                                done_truth = True
                            elif stream_name == "pred":
                                done_pred = True
                            continue

                        if stream_name == "truth":
                            seq, source_index, send_ns, vx, vy = unpack_truth(data)
                            truth[seq] = (float(vx), float(vy))
                        elif stream_name == "pred":
                            (
                                seq,
                                source_index,
                                source_send_ns,
                                recv_ns,
                                inference_us,
                                total_us,
                                vx,
                                vy,
                            ) = unpack_pred(data)
                            predictions[seq] = (
                                float(inference_us),
                                float(total_us),
                                float(vx),
                                float(vy),
                            )
                            latency_history.append(float(total_us))
                            packet_count += 1
                            if last_seq is not None and seq == last_seq:
                                duplicate_count += 1
                            last_seq = seq
                        elif stream_name == "neural":
                            seq, source_index, send_ns, counts = unpack_neural(data)
                            neural_latest = counts
                            neural_history.append(np.log1p(np.maximum(counts, 0)))
                    except (ValueError, struct.error) as exc:
                        if stream_name in ("truth", "pred", "neural"):
                            bad_packet_count += 1
                        continue

            for seq in list(predictions.keys()):
                if seq in matched or seq not in truth:
                    continue
                inference_us, total_us, vx, vy = predictions[seq]
                true_v = np.asarray(truth[seq], dtype=np.float64)
                pred_v = np.asarray([vx, vy], dtype=np.float64)
                true_position += true_v * DT
                predicted_position += pred_v * DT
                true_velocity_history.append(true_v)
                predicted_velocity_history.append(pred_v)
                true_position_history.append(true_position.copy())
                predicted_position_history.append(predicted_position.copy())
                matched.add(seq)

            if len(matched) > 600:
                old = sorted(matched)[:-500]
                for seq in old:
                    truth.pop(seq, None)
                    predictions.pop(seq, None)

            if true_position_history:
                true_arr = np.asarray(true_position_history)
                pred_arr = np.asarray(predicted_position_history)
                combined = np.vstack([true_arr, pred_arr])
                lo = combined.min(axis=0)
                hi = combined.max(axis=0)
                target_center = (lo + hi) / 2
                target_span = max(float(np.max(hi - lo)) * 1.35, 20.0)
                view_center = 0.93 * view_center + 0.07 * target_center
                view_span = 0.94 * view_span + 0.06 * target_span

        stream_time += frame_dt

        sw, sh = screen.get_size()
        screen.fill(BG)

        pygame.draw.rect(screen, (8, 12, 20), (0, 0, sw, 86))
        pygame.draw.line(screen, BORDER, (0, 86), (sw, 86), 1)

        text(screen, "REAL-TIME NEURAL DECODER", (28, 18), fonts["title"])
        text(screen, "TCN-V1 • DANDI 000404 • MONKEY J / SESSION 3", (32, 62), fonts["small"], MUTED)

        online = packet_count > 0
        text(screen, "● LIVE" if online else "○ WAITING", (sw - 220, 20), fonts["h"], GREEN if online else ORANGE)
        text(screen, f"{50:.0f} Hz", (sw - 140, 20), fonts["h"], CYAN)
        text(screen, "20 ms deadline", (sw - 150, 52), fonts["tiny"], MUTED)

        margin = 22
        top = 100
        bottom = sh - 58
        left_w = int(sw * 0.68)
        side_x = margin + left_w + 18
        side_w = sw - side_x - margin
        main_rect = pygame.Rect(margin, top, left_w - margin, bottom - top)
        panel(screen, main_rect)
        side_rect = pygame.Rect(side_x, top, side_w, bottom - top)
        panel(screen, side_rect)
        arena = main_rect.inflate(-24, -24)

        for i in range(1, 10):
            x = arena.left + i * arena.width / 10
            pygame.draw.line(screen, GRID, (x, arena.top), (x, arena.bottom), 1)
        for i in range(1, 8):
            y = arena.top + i * arena.height / 7
            pygame.draw.line(screen, GRID, (arena.left, y), (arena.right, y), 1)
        pygame.draw.line(screen, WHITE, (arena.left, arena.centery), (arena.right, arena.centery), 1)
        pygame.draw.line(screen, WHITE, (arena.centerx, arena.top), (arena.centerx, arena.bottom), 1)

        origin = to_screen((0.0, 0.0), arena)
        pygame.draw.circle(screen, WHITE, origin, 7)
        pygame.draw.circle(screen, CYAN, origin, 4)
        text(screen, "⊕ START / ORIGIN (0.00, 0.00 cm)", (arena.left + 14, arena.top + 14), fonts["small"], CYAN)

        if true_position_history and show_true:
            true_points = [to_screen(p, arena) for p in true_position_history]
            draw_trail(screen, true_points, CYAN)
            if true_points:
                glow_dot(screen, *true_points[-1], CYAN, 11)

        if predicted_position_history and show_decoded:
            pred_points = [to_screen(p, arena) for p in predicted_position_history]
            draw_trail(screen, pred_points, ORANGE)
            if pred_points:
                glow_dot(screen, *pred_points[-1], ORANGE, 10)

        if show_error and true_position_history and predicted_position_history:
            t = np.asarray(true_position_history[-1], dtype=np.float64)
            p = np.asarray(predicted_position_history[-1], dtype=np.float64)
            current_err = float(np.linalg.norm(t - p))
            t_screen = to_screen(t, arena)
            p_screen = to_screen(p, arena)
            pygame.draw.line(screen, RED, t_screen, p_screen, 2)
            pygame.draw.circle(screen, RED, p_screen, 6)
            text(screen, f"ERR {current_err:.2f} cm", (p_screen[0] + 12, p_screen[1] - 18), fonts["tiny"], RED)

        if len(true_velocity_history) > 0 and len(predicted_velocity_history) > 0:
            t_v = np.asarray(true_velocity_history[-1], dtype=np.float64)
            p_v = np.asarray(predicted_velocity_history[-1], dtype=np.float64)
            t_pos = np.asarray(true_position_history[-1], dtype=np.float64)
            p_pos = np.asarray(predicted_position_history[-1], dtype=np.float64)
            if np.linalg.norm(t_v) > 0:
                end_t = t_pos + 0.35 * t_v
                pygame.draw.line(screen, CYAN, to_screen(t_pos, arena), to_screen(end_t, arena), 2)
            if np.linalg.norm(p_v) > 0:
                end_p = p_pos + 0.35 * p_v
                pygame.draw.line(screen, ORANGE, to_screen(p_pos, arena), to_screen(end_p, arena), 2)

        text(screen, "Y", (arena.left + 10, arena.top + 12), fonts["small"], WHITE)
        text(screen, "X", (arena.right - 18, arena.centery - 18), fonts["small"], WHITE)
        for tick in range(-2, 3):
            x = arena.centerx + tick * (arena.width / 10)
            y = arena.centery + tick * (arena.height / 8)
            label_x = f"{tick * (view_span / 5):.1f}"
            label_y = f"{tick * (view_span / 5):.1f}"
            text(screen, label_x, (int(x) - 12, arena.bottom - 18), fonts["tiny"], MUTED)
            text(screen, label_y, (arena.left + 8, int(y) - 8), fonts["tiny"], MUTED)

        latency = np.asarray(latency_history, dtype=np.float64)
        p50 = np.percentile(latency, 50) if len(latency) else 0.0
        p95 = np.percentile(latency, 95) if len(latency) else 0.0
        p99 = np.percentile(latency, 99) if len(latency) else 0.0
        maximum = np.max(latency) if len(latency) else 0.0

        lat_y = top + 18
        lat_rect = pygame.Rect(side_x + 16, lat_y, side_w - 32, 220)
        panel(screen, lat_rect)
        text(screen, "LATENCY", (lat_rect.x + 16, lat_rect.y + 18), fonts["h"])
        text(screen, f"P50 {p50:5.1f} µs", (lat_rect.x + 16, lat_rect.y + 50), fonts["metric"], CYAN)
        text(screen, f"P95 {p95:5.1f} µs", (lat_rect.x + 16, lat_rect.y + 92), fonts["metric"], GREEN)
        text(screen, f"P99 {p99:5.1f} µs", (lat_rect.x + 16, lat_rect.y + 134), fonts["metric"], ORANGE)
        text(screen, f"MAX {maximum:5.1f} µs", (lat_rect.x + 16, lat_rect.y + 176), fonts["metric"], RED)

        bar_w = lat_rect.width - 32
        bar_h = 10
        bar_x = lat_rect.x + 16
        bar_y = lat_rect.y + 205
        util = min(1.0, p99 / 20000.0)
        pygame.draw.rect(screen, BORDER, (bar_x, bar_y, bar_w, bar_h), 1, border_radius=5)
        pygame.draw.rect(screen, GREEN if util < 1.0 else RED, (bar_x + 2, bar_y + 2, int((bar_w - 4) * util), bar_h - 4), border_radius=4)
        text(screen, f"{util * 100:.1f}% of 20 ms", (bar_x, bar_y + 14), fonts["tiny"], MUTED)

        q_y = top + 254
        q_rect = pygame.Rect(side_x + 16, q_y, side_w - 32, 180)
        panel(screen, q_rect)
        text(screen, "DECODING QUALITY", (q_rect.x + 16, q_rect.y + 18), fonts["h"])

        if len(true_velocity_history) >= 5:
            yt = np.asarray(true_velocity_history)
            yp = np.asarray(predicted_velocity_history)
            vel_r = np.nanmean([corr(yt[:, 0], yp[:, 0]), corr(yt[:, 1], yp[:, 1])])
            vel_r2 = r2(yt, yp)
            vel_rmse = np.sqrt(np.mean((yt - yp) ** 2))
        else:
            vel_r, vel_r2, vel_rmse = np.nan, np.nan, np.nan

        text(screen, f"r      {vel_r:.4f}" if np.isfinite(vel_r) else "r      —", (q_rect.x + 16, q_rect.y + 52), fonts["metric"], GREEN)
        text(screen, f"R²     {vel_r2:.4f}" if np.isfinite(vel_r2) else "R²     —", (q_rect.x + 16, q_rect.y + 96), fonts["metric"], CYAN)
        text(screen, f"RMSE   {vel_rmse:.4f}" if np.isfinite(vel_rmse) else "RMSE   —", (q_rect.x + 16, q_rect.y + 140), fonts["metric"], ORANGE)

        current_error = 0.0
        if true_position_history and predicted_position_history:
            current_error = float(np.linalg.norm(np.asarray(true_position_history[-1]) - np.asarray(predicted_positionHistory[-1])))
        text(screen, f"ERR {current_error:.2f} cm", (q_rect.x + 220, q_rect.y + 140), fonts["small"], RED)

        n_y = top + 454
        n_rect = pygame.Rect(side_x + 16, n_y, side_w - 32, bottom - top - 470)
        panel(screen, n_rect)
        text(screen, "NEURAL ACTIVITY", (n_rect.x + 16, n_rect.y + 18), fonts["h"])

        if show_neural:
            history = list(neural_history)
            if history:
                arr = np.asarray(history, dtype=np.float64)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                vmax = max(float(np.percentile(arr, 99)), 1.0)
                rows = 21
                cols = max(1, arr.shape[0])
                cell_w = max(2, (n_rect.width - 32) / cols)
                cell_h = max(10, (n_rect.height - 70) / rows)
                for r in range(rows):
                    for c in range(cols):
                        if c >= arr.shape[0]:
                            continue
                        val = clamp(float(arr[c, r]) / vmax)
                        color = (20 + int(200 * val), 50 + int(140 * val), 120 + int(120 * val))
                        pygame.draw.rect(screen, color, (n_rect.x + 18 + c * cell_w, n_rect.y + 44 + r * cell_h, max(2, cell_w - 1), max(4, cell_h - 1)))
                for i in range(21):
                    text(screen, str(i + 1), (n_rect.x + 6, n_rect.y + 44 + i * cell_h), fonts["tiny"], MUTED)
                text(screen, f"ACTIVE CH {np.count_nonzero(arr > 0.02)}", (n_rect.x + 180, n_rect.y + 18), fonts["tiny"], GREEN)
                text(screen, f"AGG {arr.mean():.2f}", (n_rect.x + 300, n_rect.y + 18), fonts["tiny"], CYAN)

        footer_y = sh - 40
        pygame.draw.line(screen, BORDER, (0, footer_y - 10), (sw, footer_y - 10), 1)
        text(screen, f"SEGMENT {segment_index}", (28, footer_y), fonts["small"], CYAN)
        text(screen, f"STREAM {stream_time:5.2f}s", (160, footer_y), fonts["small"], MUTED)
        text(screen, f"PACKETS {packet_count}", (335, footer_y), fonts["small"], MUTED)
        text(screen, f"DROPS {bad_packet_count}", (500, footer_y), fonts["small"], MUTED)
        text(screen, "SPACE Pause • C Center • +/- Zoom • F11 Fullscreen", (720, footer_y), fonts["small"], MUTED)

        if paused:
            overlay = pygame.Surface((400, 72), pygame.SRCALPHA)
            pygame.draw.rect(overlay, (10, 15, 24, 220), overlay.get_rect(), border_radius=12)
            text(overlay, "PAUSED — STREAM CONTINUES", (18, 18), fonts["h"], ORANGE)
            text(overlay, "SPACE to resume", (18, 42), fonts["small"], MUTED)
            screen.blit(overlay, (sw // 2 - 200, sh // 2 - 50))

        pygame.display.flip()

        if args.record and video is not None and record_accumulator >= 1 / 30:
            import cv2
            frame = pygame.surfarray.array3d(screen)
            frame = np.transpose(frame, (1, 0, 2))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video.write(frame)
            record_accumulator = 0.0

        if done_truth and done_pred:
            if done_at is None:
                done_at = time.monotonic()
            elif time.monotonic() - done_at >= args.auto_exit:
                running = False

    for sock in sockets.values():
        sock.close()

    if video is not None:
        video.release()
        print(f"✓ MP4 saved: {args.video}")

    pygame.quit()


if __name__ == "__main__":
    main()
