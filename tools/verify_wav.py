#!/usr/bin/env python3
"""Validate a synthesized WAV file (stdlib only).

Supports PCM 16/24/32-bit and IEEE float 32-bit, mono or multi-channel.
Used by the macOS real-model CI job to assert sample rate, duration and
non-silence without requiring numpy/soundfile on the runner.
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path


def read_wav(path: Path):
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    pos = 12
    fmt = None
    audio = None
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        payload = data[pos + 8:pos + 8 + size]
        if chunk_id == b"fmt ":
            if len(payload) < 16:
                raise ValueError(f"{path}: truncated fmt chunk")
            tag, channels, rate, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", payload, 0)
            fmt = {"tag": tag, "channels": channels, "rate": rate, "bits": bits, "block_align": block_align}
        elif chunk_id == b"data":
            audio = payload
            break
        pos += 8 + size + (size & 1)
    if fmt is None or audio is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    return fmt, audio


def analyze(path: Path):
    fmt, audio = read_wav(path)
    tag = fmt["tag"]
    channels = fmt["channels"]
    bits = fmt["bits"]
    block = fmt["block_align"]
    frames = len(audio) // block if block else 0
    peak = 0.0
    sum_sq = 0.0
    count = 0
    if tag == 3 and bits == 32:
        samples = struct.unpack("<%df" % (len(audio) // 4), audio[:len(audio) // 4 * 4])
        for v in samples:
            if not math.isfinite(v):
                raise ValueError(f"{path}: non-finite float sample")
            av = abs(v)
            if av > peak:
                peak = av
            sum_sq += v * v
            count += 1
    elif tag == 1 and bits == 16:
        samples = struct.unpack("<%dh" % (len(audio) // 2), audio[:len(audio) // 2 * 2])
        for v in samples:
            av = abs(v) / 32768.0
            if av > peak:
                peak = av
            sum_sq += (v / 32768.0) ** 2
            count += 1
    elif tag == 1 and bits == 24:
        for i in range(0, len(audio) - 2, 3):
            raw = audio[i] | (audio[i + 1] << 8) | (audio[i + 2] << 16)
            if raw & 0x800000:
                raw -= 0x1000000
            v = raw / 8388608.0
            av = abs(v)
            if av > peak:
                peak = av
            sum_sq += v * v
            count += 1
    elif tag == 1 and bits == 32:
        samples = struct.unpack("<%di" % (len(audio) // 4), audio[:len(audio) // 4 * 4])
        for v in samples:
            av = abs(v) / 2147483648.0
            if av > peak:
                peak = av
            sum_sq += (v / 2147483648.0) ** 2
            count += 1
    else:
        raise ValueError(f"{path}: unsupported WAV format tag={tag} bits={bits}")
    duration = frames / float(fmt["rate"]) if fmt["rate"] else 0.0
    rms = math.sqrt(sum_sq / count) if count else 0.0
    return {
        "path": str(path),
        "sample_rate": fmt["rate"],
        "channels": channels,
        "bits": bits,
        "format_tag": tag,
        "frames": frames,
        "duration": duration,
        "peak": peak,
        "rms": rms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--channels", type=int)
    parser.add_argument("--min-duration", type=float, default=0.0)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--min-rms", type=float, default=0.0)
    parser.add_argument("--min-peak", type=float, default=0.0)
    args = parser.parse_args()

    try:
        info = analyze(args.path)
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {args.path}: {exc}", file=sys.stderr)
        return 1
    print(
        f"WAV {info['path']}: sr={info['sample_rate']} ch={info['channels']} bits={info['bits']} "
        f"tag={info['format_tag']} frames={info['frames']} duration={info['duration']:.3f}s "
        f"peak={info['peak']:.4f} rms={info['rms']:.4f}"
    )
    errors = []
    if args.sample_rate is not None and info["sample_rate"] != args.sample_rate:
        errors.append(f"sample_rate {info['sample_rate']} != {args.sample_rate}")
    if args.channels is not None and info["channels"] != args.channels:
        errors.append(f"channels {info['channels']} != {args.channels}")
    if info["duration"] < args.min_duration:
        errors.append(f"duration {info['duration']:.3f}s < {args.min_duration}s")
    if args.max_duration is not None and info["duration"] > args.max_duration:
        errors.append(f"duration {info['duration']:.3f}s > {args.max_duration}s")
    if info["rms"] < args.min_rms:
        errors.append(f"rms {info['rms']:.4f} < {args.min_rms}")
    if info["peak"] < args.min_peak:
        errors.append(f"peak {info['peak']:.4f} < {args.min_peak}")
    if errors:
        print("FAIL " + "; ".join(errors), file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
