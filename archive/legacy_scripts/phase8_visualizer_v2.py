#!/usr/bin/env python3
"""
Phase 8: Real-Time Neural Decoder Visualization
Research-grade visualization for decoding performance demonstration.
"""
from __future__ import annotations

import argparse
import socket
import struct
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame

from phase8_protocol import is_done, is_reset, unpack_neural, unpack_pred, unpack_truth

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# ============================================================
# VISUAL THEME - Professional Neurotechnology UI
# ============================================================
BG_DARK     = (8, 10, 16)
BG_PANEL    = (12, 15, 28)
BORDER_HI   = (60, 80, 120)
BORDER_LO   = (30, 45, 75)
GRID_MINOR  = (28, 38, 65)
GRID_MAJOR  = (45, 65, 100)

WHITE       = (240, 245, 255)
MUTED       = (140, 160, 190)
CYAN_HI     = (80, 220, 255)
LIME        = (100, 245, 140)
RED_HOT     = (255, 100, 110)
ORANGE_WARM = (255, 160, 80)
AMBER       = (255, 200, 80)
PURPLE_DIM  = (180, 140, 255)

# Color temperature scheme
TRUE_COLOR     = LIME        # Ground truth trajectory
PRED_COLOR     = CYAN_HI     # Predicted trajectory
ERROR_COLOR    = RED_HOT     # Error vector
SEGMENT_COLOR  = ORANGE_WARM # Segment indicator
NEURAL_COLD    = (30, 60, 180)    # Low neural activity
NEURAL_HOT     = (255, 100, 50)   # High neural activity


def format_metric(v, fmt="n"):
    """Format value with unit abbreviation."""
    if np.isnan(v) or np.isinf(v):
        return "—"
    if fmt == "n":  # nanoseconds/microseconds
        if abs(v) < 1e-6:
            return f"{v*1e9:.1f}ns"
        elif abs(v) < 1e-3:
            return f"{v*1e6:.1f}µs"
        elif abs(v) < 1:
            return f"{v*1e3:.1f}ms"
        else:
            return f"{v:.2f}s"
    elif fmt == "r":  # correlation/R²
        return f"{v:.4f}"
    elif fmt == "e":  # error/RMSE
        return f"{v:.3e}"
    return str(v)


def colormap_viridis(value):
    """Viridis colormap: 0 (dark) to 1 (bright yellow)."""
    value = np.clip(value, 0.0, 1.0)
    # Viridis approximation
    if value < 0.25:
        r = 0; g = int(255 * value * 2); b = int(127 + 128 * value)
    elif value < 0.5:
        r = 0; g = int(100 + 155 * (value - 0.25) * 4); b = int(127 - 50 * (value - 0.25) * 4)
    elif value < 0.75:
        r = int(255 * (value - 0.5) * 4); g = int(200 + 55 * (value - 0.5) * 4); b = 50
    else:
        r = int(200 + 55 * (value - 0.75) * 4); g = int(255 + 0 * (value - 0.75)); b = 20
    return (int(r), int(g), int(b))


def draw_fading_trail(surface, positions, color, max_width=6, fade_time=3.0):
    """
    Draw trajectory trail with time-based opacity fade.
    positions: deque of (timestamp, screen_pos) tuples
    """
    if len(positions) < 2:
        return
    
    now = time.monotonic()
    positions_list = list(positions)
    n = len(positions_list)
    
    for i in range(1, n):
        t_past, pos_past = positions_list[i - 1]
        t_curr, pos_curr = positions_list[i]
        
        # Age-based alpha: older = more transparent
        age = now - t_curr
        alpha = max(0, 1.0 - age / fade_time)  # 1.0 (fresh) to 0.0 (old)
        
        if alpha < 0.01:
            continue
        
        # Line width increases toward present
        norm_age = age / fade_time
        width = max(1, int(max_width * (1.0 - norm_age ** 1.5)))
        
        # Color fade
        c = tuple(int(v * alpha) for v in color)
        
        pygame.draw.line(surface, c, pos_past, pos_curr, width)


def draw_deadline_gauge(surface, latency_us, deadline_us=20000, x=0, y=0, width=200, height=20):
    """Draw horizontal deadline gauge."""
    ratio = min(1.0, latency_us / deadline_us)
    color = LIME if ratio < 0.5 else (AMBER if ratio < 0.8 else RED_HOT)
    
    # Background
    pygame.draw.rect(surface, BG_PANEL, (x, y, width, height), border_radius=4)
    pygame.draw.rect(surface, BORDER_LO, (x, y, width, height), width=1, border_radius=4)
    
    # Fill
    fill_w = max(1, int(width * ratio))
    pygame.draw.rect(surface, color, (x, y, fill_w, height), border_radius=4)
    
    # Deadline line at 80%
    deadline_x = int(x + width * 0.8)
    pygame.draw.line(surface, ORANGE_WARM, (deadline_x, y), (deadline_x, y + height), 2)


def draw_neural_heatmap(surface, neural_history, x, y, width, height, num_channels=21):
    """
    Draw 21-channel neural activity heatmap.
    neural_history: deque of log-normalized activity arrays [21]
    """
    if len(neural_history) < 2:
        return
    
    hist_len = len(neural_history)
    time_samples = min(hist_len, width)
    
    # Background panel
    pygame.draw.rect(surface, BG_PANEL, (x, y, width, height), border_radius=6)
    pygame.draw.rect(surface, BORDER_LO, (x, y, width, height), width=1, border_radius=6)
    
    # Get recent history
    recent = list(neural_history)[-time_samples:]
    
    # Normalize across time and channels
    data_matrix = np.array(recent).T  # [21, time_samples]
    if data_matrix.size > 0:
        p_min = np.percentile(data_matrix, 2)
        p_max = np.percentile(data_matrix, 98)
        denom = max(1e-6, p_max - p_min)
        data_norm = (data_matrix - p_min) / denom
        data_norm = np.clip(data_norm, 0.0, 1.0)
        
        # Draw heatmap
        px_width = max(1, width // time_samples)
        px_height = max(1, height // num_channels)
        
        for ch in range(num_channels):
            for t in range(time_samples):
                val = data_norm[ch, t]
                col = colormap_viridis(val)
                
                px_x = x + t * px_width
                px_y = y + ch * px_height
                
                pygame.draw.rect(surface, col, (px_x, px_y, px_width + 1, px_height + 1))


def draw_text_block(surface, lines, x, y, font_small, font_tiny, color_title=WHITE, color_val=CYAN_HI):
    """Draw a multi-line metrics block."""
    for i, line in enumerate(lines):
        if isinstance(line, tuple):
            label, value = line
            # Label in muted, value in bright
            surface.blit(font_small.render(label, True, MUTED), (x, y + i * 20))
            surface.blit(font_small.render(str(value), True, color_val), (x + 120, y + i * 20))
        else:
            surface.blit(font_small.render(line, True, color_title), (x, y + i * 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth-port", type=int, default=5007)
    parser.add_argument("--pred-port", type=int, default=5006)
    parser.add_argument("--neural-port", type=int, default=5008)
    parser.add_argument("--video", type=Path, default=Path("results/phase8/phase8_neural_stream_demo.mp4"))
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--auto-exit", type=float, default=2.5)
    args = parser.parse_args()

    # ============================================================
    # UDP SOCKETS
    # ============================================================
    sockets = {}
    for name, port in (
        ("truth", args.truth_port),
        ("pred", args.pred_port),
        ("neural", args.neural_port),
    ):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", port))
        sock.setblocking(False)
        sockets[name] = sock

    # ============================================================
    # PYGAME SETUP
    # ============================================================
    pygame.init()
    
    flags = pygame.FULLSCREEN if args.fullscreen else pygame.RESIZABLE
    screen = pygame.display.set_mode(
        ((0, 0) if args.fullscreen else (1920, 1080)),
        flags
    )
    pygame.display.set_caption("Real-Time Neural Decoder — Phase 8 Live")
    clock = pygame.time.Clock()
    
    fonts = {
        "title": pygame.font.SysFont("Ubuntu Mono", 32, bold=True),
        "h1": pygame.font.SysFont("Ubuntu Mono", 20, bold=True),
        "metric": pygame.font.SysFont("Ubuntu Mono", 18, bold=True),
        "small": pygame.font.SysFont("Ubuntu Mono", 14),
        "tiny": pygame.font.SysFont("Ubuntu Mono", 11),
    }

    # ============================================================
    # STATE
    # ============================================================
    truth_positions = {}
    pred_positions = {}
    neural_activity = deque(maxlen=200)  # 200 * 50Hz = 4 seconds
    
    # Trajectory trails: deque of (timestamp, screen_pos)
    true_trail = deque(maxlen=250)  # ~5 seconds at 50 Hz
    pred_trail = deque(maxlen=250)
    
    matched_seqs = set()
    packet_count = 0
    packet_drops = 0
    last_seq = None
    duplicate_count = 0
    
    segment_number = 0
    stream_start_time = time.monotonic()
    done_truth = False
    done_pred = False
    
    # Position integration (from velocity)
    true_position = np.zeros(2, dtype=np.float64)
    pred_position = np.zeros(2, dtype=np.float64)
    
    # Running metrics
    latencies = deque(maxlen=300)
    true_history = deque(maxlen=500)
    pred_history = deque(maxlen=500)
    
    # Camera
    view_center = np.zeros(2)
    view_span = 50.0
    view_padding = 1.3
    
    running = True
    fullscreen = args.fullscreen
    
    # Video output
    video = None
    if args.record and CV2_AVAILABLE:
        try:
            args.video.parent.mkdir(parents=True, exist_ok=True)
            
            # Try multiple codecs in order of preference
            codecs = [
                ('mp4v', cv2.VideoWriter_fourcc(*"mp4v")),
                ('h264', cv2.VideoWriter_fourcc(*"h264")),
                ('MJPG', cv2.VideoWriter_fourcc(*"MJPG")),
                ('XVID', cv2.VideoWriter_fourcc(*"XVID")),
            ]
            
            for codec_name, fourcc in codecs:
                try:
                    test_video = cv2.VideoWriter(
                        str(args.video),
                        fourcc,
                        30.0,
                        (screen.get_width(), screen.get_height()),
                    )
                    if test_video.isOpened():
                        video = test_video
                        print(f"✓ Video recording initialized with {codec_name} codec", file=sys.stderr, flush=True)
                        break
                    else:
                        test_video.release()
                except Exception as e:
                    pass
            
            if video is None:
                print(f"WARNING: MP4 recording unavailable (no codec worked)", file=sys.stderr, flush=True)
                
        except Exception as e:
            print(f"WARNING: MP4 recording unavailable: {e}", file=sys.stderr, flush=True)
            video = None
    elif args.record and not CV2_AVAILABLE:
        print("WARNING: MP4 recording unavailable (cv2 not found)", file=sys.stderr, flush=True)

    # ============================================================
    # MAIN LOOP
    # ============================================================
    while running:
        frame_dt = clock.tick(30) / 1000.0  # 30 FPS rendering target
        stream_elapsed = time.monotonic() - stream_start_time

        # ----------------------------------------
        # EVENT HANDLING
        # ----------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    screen = pygame.display.set_mode(
                        ((0, 0) if fullscreen else (1920, 1080)),
                        pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE,
                    )
                    if video is not None:
                        video.release()
                        video = None

        # ----------------------------------------
        # RECEIVE UDP PACKETS
        # ----------------------------------------
        for stream_name, sock in sockets.items():
            while True:
                try:
                    data, _ = sock.recvfrom(65535)
                except BlockingIOError:
                    break

                try:
                    if is_reset(data):
                        # Reset trajectory and statistics on segment boundary
                        true_position = np.zeros(2, dtype=np.float64)
                        pred_position = np.zeros(2, dtype=np.float64)
                        true_trail.clear()
                        pred_trail.clear()
                        true_history.clear()
                        pred_history.clear()
                        matched_seqs.clear()
                        segment_number += 1
                        continue

                    if is_done(data):
                        if stream_name == "truth":
                            done_truth = True
                        elif stream_name == "pred":
                            done_pred = True
                        continue

                    # ---- TRUTH PACKETS ----
                    if stream_name == "truth":
                        seq, source_idx, send_ns, vx, vy = unpack_truth(data)
                        true_position += np.array([vx, vy], dtype=np.float64) * 0.02
                        truth_positions[seq] = true_position.copy()

                    # ---- PREDICTION PACKETS ----
                    elif stream_name == "pred":
                        seq, src_idx, src_ns, recv_ns, inf_us, total_us, vx, vy = unpack_pred(data)
                        pred_position += np.array([vx, vy], dtype=np.float64) * 0.02
                        pred_positions[seq] = pred_position.copy()
                        latencies.append(total_us)
                        packet_count += 1
                        
                        if last_seq is not None and seq == last_seq:
                            duplicate_count += 1
                        last_seq = seq

                    # ---- NEURAL PACKETS ----
                    elif stream_name == "neural":
                        seq, src_idx, send_ns, counts = unpack_neural(data)
                        # Log normalization for visibility
                        log_counts = np.log1p(np.maximum(counts, 0.0))
                        neural_activity.append(log_counts)

                except (ValueError, struct.error) as exc:
                    print(f"ERROR [{stream_name}]: {exc}", file=sys.stderr, flush=True)
                    continue

        # ----------------------------------------
        # MATCH & INTEGRATE TRAJECTORIES
        # ----------------------------------------
        for seq in list(pred_positions.keys()):
            if seq in matched_seqs or seq not in truth_positions:
                continue
            
            true_pos = truth_positions[seq]
            pred_pos = pred_positions[seq]
            
            true_history.append(true_pos)
            pred_history.append(pred_pos)
            matched_seqs.add(seq)
            
            # Add to trails with timestamp
            now = time.monotonic()
            true_trail.append((now, true_pos.copy()))
            pred_trail.append((now, pred_pos.copy()))

        # ----------------------------------------
        # AUTO-SCALE CAMERA
        # ----------------------------------------
        if true_history and pred_history:
            true_arr = np.array(list(true_history))
            pred_arr = np.array(list(pred_history))
            combined = np.vstack([true_arr, pred_arr])
            
            lo = np.percentile(combined, 5, axis=0)
            hi = np.percentile(combined, 95, axis=0)
            center = (lo + hi) / 2
            span = max(np.max(hi - lo) * view_padding, 15.0)
            
            # Smooth camera movement
            view_center = 0.92 * view_center + 0.08 * center
            view_span = 0.94 * view_span + 0.06 * span

        # ----------------------------------------
        # COMPUTE METRICS
        # ----------------------------------------
        r_metric = np.nan
        r2_metric = np.nan
        rmse_metric = np.nan
        
        if len(true_history) >= 5 and len(pred_history) >= 5:
            true_arr = np.array(list(true_history))
            pred_arr = np.array(list(pred_history))
            
            # Correlation
            true_flat = true_arr.flatten()
            pred_flat = pred_arr.flatten()
            true_norm = (true_flat - true_flat.mean())
            pred_norm = (pred_flat - pred_flat.mean())
            denom = np.sqrt(np.sum(true_norm**2) * np.sum(pred_norm**2))
            if denom > 1e-12:
                r_metric = np.sum(true_norm * pred_norm) / denom
            
            # R²
            ss_res = np.sum((true_flat - pred_flat) ** 2)
            ss_tot = np.sum((true_flat - true_flat.mean()) ** 2)
            if ss_tot > 1e-12:
                r2_metric = 1.0 - ss_res / ss_tot
            
            # RMSE
            rmse_metric = np.sqrt(np.mean((true_flat - pred_flat) ** 2))

        # ----------------------------------------
        # RENDER
        # ----------------------------------------
        sw, sh = screen.get_width(), screen.get_height()
        screen.fill(BG_DARK)

        # ---- HEADER ----
        pygame.draw.rect(screen, BG_PANEL, (0, 0, sw, 60))
        pygame.draw.line(screen, BORDER_HI, (0, 60), (sw, 60), 2)
        
        status_str = "● STREAMING" if packet_count > 0 else "○ WAITING"
        status_color = LIME if packet_count > 0 else ORANGE_WARM
        
        screen.blit(fonts["title"].render("REAL-TIME NEURAL DECODER", True, WHITE), (20, 12))
        screen.blit(fonts["h1"].render(status_str, True, status_color), (sw - 220, 16))
        screen.blit(fonts["tiny"].render(f"Segment {segment_number} • {packet_count} packets • 50 Hz", True, MUTED), 
                    (sw - 220, 38))

        # ---- MAIN ARENA (left 60%) ----
        arena_left = 20
        arena_top = 80
        arena_width = int(sw * 0.58) - 40
        arena_height = sh - 120
        
        # Arena background
        pygame.draw.rect(screen, BG_PANEL, (arena_left, arena_top, arena_width, arena_height), border_radius=8)
        pygame.draw.rect(screen, BORDER_HI, (arena_left, arena_top, arena_width, arena_height), width=2, border_radius=8)
        
        # Grid
        grid_major_spacing = 20
        for i in range(0, arena_width, grid_major_spacing):
            pygame.draw.line(screen, GRID_MINOR, (arena_left + i, arena_top), (arena_left + i, arena_top + arena_height), 1)
        for i in range(0, arena_height, grid_major_spacing):
            pygame.draw.line(screen, GRID_MINOR, (arena_left, arena_top + i), (arena_left + arena_width, arena_top + i), 1)
        
        # Center crosshairs
        cx = arena_left + arena_width // 2
        cy = arena_top + arena_height // 2
        pygame.draw.line(screen, GRID_MAJOR, (cx - 15, cy), (cx + 15, cy), 1)
        pygame.draw.line(screen, GRID_MAJOR, (cx, cy - 15), (cx, cy + 15), 1)
        
        # TRAJECTORY RENDERING
        if view_span > 1e-6:
            scale = min(arena_width, arena_height) / view_span
            
            # Convert positions to screen coords
            def world_to_screen(pos):
                rel = pos - view_center
                screen_pos = np.array([
                    cx + rel[0] * scale,
                    cy - rel[1] * scale  # Y inverted for screen coords
                ])
                return tuple(screen_pos.astype(int))
            
            # Draw true trajectory
            if len(true_history) >= 2:
                true_screen_trail = deque(maxlen=len(true_trail))
                for t, pos in true_trail:
                    true_screen_trail.append((t, world_to_screen(pos)))
                draw_fading_trail(screen, true_screen_trail, TRUE_COLOR, max_width=8, fade_time=3.0)
            
            # Draw predicted trajectory
            if len(pred_history) >= 2:
                pred_screen_trail = deque(maxlen=len(pred_trail))
                for t, pos in pred_trail:
                    pred_screen_trail.append((t, world_to_screen(pos)))
                draw_fading_trail(screen, pred_screen_trail, PRED_COLOR, max_width=8, fade_time=3.0)
            
            # Draw latest positions with error vector
            if true_history and pred_history:
                true_sc = world_to_screen(true_position)
                pred_sc = world_to_screen(pred_position)
                
                # TRUE marker
                pygame.draw.circle(screen, TRUE_COLOR, true_sc, 12)
                pygame.draw.circle(screen, WHITE, true_sc, 12, width=2)
                screen.blit(fonts["tiny"].render("T", True, BG_DARK), (true_sc[0] - 3, true_sc[1] - 4))
                
                # PREDICTED marker
                pygame.draw.circle(screen, PRED_COLOR, pred_sc, 12)
                pygame.draw.circle(screen, WHITE, pred_sc, 12, width=2)
                screen.blit(fonts["tiny"].render("D", True, BG_DARK), (pred_sc[0] - 3, pred_sc[1] - 4))
                
                # Error vector
                pygame.draw.line(screen, ERROR_COLOR, true_sc, pred_sc, 2)
                error_dist = np.linalg.norm(true_position - pred_position)
                error_text = f"Err: {error_dist:.2f}"
                screen.blit(fonts["tiny"].render(error_text, True, ERROR_COLOR), (true_sc[0] + 20, true_sc[1] - 10))

        # ---- RIGHT PANEL (40%) ----
        panel_left = arena_left + arena_width + 30
        panel_top = arena_top
        panel_width = sw - panel_left - 20
        
        # Neural heatmap (top right)
        neural_h = int(arena_height * 0.25)
        draw_neural_heatmap(screen, neural_activity, panel_left, panel_top, panel_width, neural_h, num_channels=21)
        
        # Label
        screen.blit(fonts["small"].render("21-Channel Neural Activity (21×200)", True, WHITE), 
                   (panel_left, panel_top - 22))
        
        # Metrics panels below heatmap
        metrics_top = panel_top + neural_h + 20
        metrics_col1_x = panel_left
        metrics_col2_x = panel_left + panel_width // 2
        
        # LATENCY PANEL
        pygame.draw.rect(screen, BG_PANEL, (metrics_col1_x, metrics_top, panel_width // 2 - 10, 100), border_radius=6)
        pygame.draw.rect(screen, BORDER_LO, (metrics_col1_x, metrics_top, panel_width // 2 - 10, 100), width=1, border_radius=6)
        
        screen.blit(fonts["small"].render("Latency (µs)", True, WHITE), (metrics_col1_x + 12, metrics_top + 8))
        
        if latencies:
            p50 = np.percentile(list(latencies), 50)
            p99 = np.percentile(list(latencies), 99)
            lat_max = max(latencies)
            
            screen.blit(fonts["tiny"].render(f"P50: {p50:.0f}", True, CYAN_HI), (metrics_col1_x + 12, metrics_top + 28))
            screen.blit(fonts["tiny"].render(f"P99: {p99:.0f}", True, ORANGE_WARM), (metrics_col1_x + 12, metrics_top + 46))
            screen.blit(fonts["tiny"].render(f"MAX: {lat_max:.0f}", True, RED_HOT), (metrics_col1_x + 12, metrics_top + 64))
            
            # Draw deadline gauge
            draw_deadline_gauge(screen, p99, deadline_us=20000, 
                               x=metrics_col1_x + 12, y=metrics_top + 82, 
                               width=panel_width // 2 - 30, height=10)

        # ACCURACY PANEL
        pygame.draw.rect(screen, BG_PANEL, (metrics_col2_x, metrics_top, panel_width // 2 - 10, 100), border_radius=6)
        pygame.draw.rect(screen, BORDER_LO, (metrics_col2_x, metrics_top, panel_width // 2 - 10, 100), width=1, border_radius=6)
        
        screen.blit(fonts["small"].render("Accuracy", True, WHITE), (metrics_col2_x + 12, metrics_top + 8))
        screen.blit(fonts["tiny"].render(f"r:    {format_metric(r_metric, 'r')}", True, CYAN_HI), (metrics_col2_x + 12, metrics_top + 28))
        screen.blit(fonts["tiny"].render(f"R²:   {format_metric(r2_metric, 'r')}", True, LIME), (metrics_col2_x + 12, metrics_top + 46))
        screen.blit(fonts["tiny"].render(f"RMSE: {format_metric(rmse_metric, 'e')}", True, MUTED), (metrics_col2_x + 12, metrics_top + 64))

        # STREAM INFO PANEL
        info_top = metrics_top + 110
        pygame.draw.rect(screen, BG_PANEL, (metrics_col1_x, info_top, panel_width - 20, 80), border_radius=6)
        pygame.draw.rect(screen, BORDER_LO, (metrics_col1_x, info_top, panel_width - 20, 80), width=1, border_radius=6)
        
        screen.blit(fonts["small"].render("Stream Info", True, WHITE), (metrics_col1_x + 12, info_top + 8))
        
        elapsed_min = int(stream_elapsed // 60)
        elapsed_sec = stream_elapsed % 60
        screen.blit(fonts["tiny"].render(f"Time:    {elapsed_min:02d}:{elapsed_sec:05.2f}s", True, CYAN_HI), 
                   (metrics_col1_x + 12, info_top + 28))
        screen.blit(fonts["tiny"].render(f"Segment: {segment_number}", True, SEGMENT_COLOR), 
                   (metrics_col1_x + 12, info_top + 46))
        screen.blit(fonts["tiny"].render(f"Packets: {packet_count}  Matched: {len(matched_seqs)}", True, LIME), 
                   (metrics_col1_x + 12, info_top + 64))

        # ---- FOOTER ----
        footer_y = sh - 35
        pygame.draw.line(screen, BORDER_HI, (0, footer_y - 10), (sw, footer_y - 10), 2)
        
        help_text = "F11: Fullscreen  |  ESC: Exit"
        screen.blit(fonts["tiny"].render(help_text, True, MUTED), (20, footer_y))
        
        fps_text = f"{clock.get_fps():.1f} FPS"
        screen.blit(fonts["tiny"].render(fps_text, True, CYAN_HI), (sw - 120, footer_y))

        # ----------------------------------------
        # VIDEO RECORDING
        # ----------------------------------------
        pygame.display.flip()
        
        if video is not None and CV2_AVAILABLE:
            try:
                frame_surf = pygame.image.tostring(screen, "RGB")
                frame_arr = np.frombuffer(frame_surf, dtype=np.uint8).reshape((sh, sw, 3))
                frame_bgr = cv2.cvtColor(frame_arr, cv2.COLOR_RGB2BGR)
                video.write(frame_bgr)
            except Exception as e:
                print(f"ERROR writing video frame: {e}", file=sys.stderr, flush=True)

        # ----------------------------------------
        # EXIT CONDITIONS
        # ----------------------------------------
        if done_truth and done_pred:
            # Wait for visual completion
            if len(matched_seqs) > 0:
                time.sleep(1.0)
            running = False

    # ============================================================
    # CLEANUP
    # ============================================================
    if video is not None:
        video.release()
    
    for sock in sockets.values():
        sock.close()
    
    pygame.quit()
    
    print(f"\n✓ Visualization complete")
    if video is not None:
        print(f"  Video saved: {args.video}")
    

if __name__ == "__main__":
    main()
