#!/usr/bin/env python3
"""Generate the DeFormer Studio app icon (1024x1024 RGBA PNG) using only stdlib."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path


W = H = 1024


def rounded_rect_coverage(px: float, py: float, x0: float, y0: float, x1: float, y1: float, r: float) -> float:
    """Anti-aliased coverage of a rounded rectangle at pixel center (px, py)."""
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    hx = (x1 - x0) * 0.5 - r
    hy = (y1 - y0) * 0.5 - r
    qx = abs(px - cx) - hx
    qy = abs(py - cy) - hy
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    dist = min(max(qx, qy), 0.0) + outside - r
    return max(0.0, min(1.0, 0.5 - dist))


def blend(buf: bytearray, idx: int, r: float, g: float, b: float, a: float) -> None:
    src_a = max(0.0, min(1.0, a))
    if src_a <= 0.0:
        return
    dst_r, dst_g, dst_b, dst_a = buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]
    da = dst_a / 255.0
    out_a = src_a + da * (1.0 - src_a)
    if out_a <= 0.0:
        return
    for out, src, dst in ((0, r, dst_r), (1, g, dst_g), (2, b, dst_b)):
        val = (src * src_a + dst * da * (1.0 - src_a)) / out_a
        buf[idx + out] = int(max(0.0, min(255.0, val + 0.5)))
    buf[idx + 3] = int(max(0.0, min(255.0, out_a * 255.0 + 0.5)))


def render_icon() -> bytes:
    buf = bytearray(W * H * 4)

    # Rounded-square app tile with a warm amber gradient.
    inset = 84.0
    radius = 190.0
    top = (255, 213, 128)
    bottom = (236, 154, 44)
    for y in range(H):
        ty = y / (H - 1)
        # ease-out gradient
        t = 1.0 - (1.0 - ty) ** 1.25
        base_r = top[0] + (bottom[0] - top[0]) * t
        base_g = top[1] + (bottom[1] - top[1]) * t
        base_b = top[2] + (bottom[2] - top[2]) * t
        for x in range(W):
            idx = (y * W + x) * 4
            cov = rounded_rect_coverage(x + 0.5, y + 0.5, inset, inset, W - inset, H - inset, radius)
            if cov <= 0.0:
                continue
            # Gentle diagonal sheen near the top-left for depth.
            sheen = max(0.0, 1.0 - ((x + y) / (W * 1.15))) * 26.0
            r = min(255.0, base_r + sheen)
            g = min(255.0, base_g + sheen * 0.85)
            b = min(255.0, base_b + sheen * 0.55)
            # Subtle darkening toward the bottom edge.
            shade = max(0.0, (y / H - 0.72)) * 34.0
            r -= shade
            g -= shade * 1.1
            b -= shade * 1.2
            buf[idx] = int(r)
            buf[idx + 1] = int(g)
            buf[idx + 2] = int(b)
            buf[idx + 3] = int(cov * 255.0 + 0.5)

    # Inner highlight ring (1.5% white) to mimic a polished macOS icon bevel.
    ring_outer = 1024.0
    for y in range(int(inset), int(H - inset)):
        for x in range(int(inset), int(W - inset)):
            idx = (y * W + x) * 4
            if buf[idx + 3] == 0:
                continue
            outer = rounded_rect_coverage(x + 0.5, y + 0.5, inset + 5, inset + 5, ring_outer - inset - 5, ring_outer - inset - 5, radius - 5)
            inner = rounded_rect_coverage(x + 0.5, y + 0.5, inset + 12, inset + 12, ring_outer - inset - 12, ring_outer - inset - 12, radius - 12)
            edge = max(0.0, outer - inner)
            if edge > 0.0:
                blend(buf, idx, 255.0, 255.0, 255.0, edge * 0.14)

    # Dark waveform bars in the center.
    bar_w = 58.0
    gap = 38.0
    counts = 7
    total_w = counts * bar_w + (counts - 1) * gap
    start_x = (W - total_w) * 0.5
    heights = [214.0, 404.0, 292.0, 522.0, 332.0, 446.0, 232.0]
    bar_color = (26, 18, 6)
    for i, h in enumerate(heights):
        x0 = start_x + i * (bar_w + gap)
        x1 = x0 + bar_w
        y0 = (H - h) * 0.5
        y1 = y0 + h
        r = bar_w * 0.5
        for y in range(int(y0) - 1, int(y1) + 2):
            for x in range(int(x0) - 1, int(x1) + 2):
                if x < 0 or y < 0 or x >= W or y >= H:
                    continue
                cov = rounded_rect_coverage(x + 0.5, y + 0.5, x0, y0, x1, y1, r)
                if cov <= 0.0:
                    continue
                idx = (y * W + x) * 4
                # Slight vertical gloss: lighter at the top of each bar.
                t = (y - y0) / max(h, 1.0)
                lift = max(0.0, 0.18 - t * 0.4) * 70.0
                blend(
                    buf,
                    idx,
                    bar_color[0] + lift,
                    bar_color[1] + lift * 0.8,
                    bar_color[2] + lift * 0.4,
                    cov * 0.94,
                )

    return bytes(buf)


def write_png(path: Path, rgba: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = W * 4
    for y in range(H):
        raw.append(0)  # filter type: None
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("usage: make_icon.py <output.png>\n")
        return 2
    out = Path(sys.argv[1])
    rgba = render_icon()
    write_png(out, rgba)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
