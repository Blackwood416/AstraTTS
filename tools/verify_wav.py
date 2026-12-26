#!/usr/bin/env python3
"""Validate a synthesized WAV file (stdlib only).

Supports PCM 16/24/32-bit and IEEE float 32-bit, mono or multi-channel.
Used by the macOS real-model CI job to assert sample rate, duration,
non-silence and file integrity without requiring numpy/soundfile.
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
    data_chunk_size = None
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunk_end = pos + 8 + size
        if chunk_end > len(data):
            raise ValueError(f"{path}: truncated {chunk_id!r} chunk (declared {size} bytes, only {len(data) - pos - 8} available)")
        payload = data[pos + 8:chunk_end]
        if chunk_id == b"fmt ":
            if len(payload) < 16:
                raise ValueError(f"{path}: truncated fmt chunk")
            tag, channels, rate, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", payload, 0)
            fmt = {"tag": tag, "channels": channels, "rate": rate, "bits": bits, "block_align": block_align}
        elif chunk_id == b"data" and audio is None:
            audio = payload
            data_chunk_size = size
        pos = chunk_end + (size & 1)
    if fmt is None:
        raise ValueError(f"{path}: missing fmt chunk")
    if audio is None:
        raise ValueError(f"{path}: missing data chunk")

    channels = fmt["channels"]
    rate = fmt["rate"]
    bits = fmt["bits"]
    block = fmt["block_align"]
    tag = fmt["tag"]
    if channels <= 0:
        raise ValueError(f"{path}: invalid channel count {channels}")
    if rate <= 0:
        raise ValueError(f"{path}: invalid sample rate {rate}")
    if tag == 3:
        if bits != 32:
            raise ValueError(f"{path}: IEEE float WAV must be 32-bit, got {bits}")
    elif tag == 1:
        if bits not in (16, 24, 32):
            raise ValueError(f"{path}: unsupported PCM bit depth {bits}")
    else:
        raise ValueError(f"{path}: unsupported WAV format tag {tag}")
    expected_block = channels * (bits // 8)
    if block != expected_block:
        raise ValueError(f"{path}: block_align {block} != channels * bytes_per_sample ({expected_block})")
    if len(audio) == 0:
        raise ValueError(f"{path}: empty data chunk")
    if len(audio) % block != 0:
        raise ValueError(f"{path}: data length {len(audio)} is not a multiple of block_align {block}")
    return fmt, audio, data_chunk_size


def analyze(path: Path):
    fmt, audio, data_chunk_size = read_wav(path)
    tag = fmt["tag"]
    channels = fmt["channels"]
    bits = fmt["bits"]
    block = fmt["block_align"]
    frames = len(audio) // block
    peak = 0.0
    sum_sq = 0.0
    count = 0
    if tag == 3:
        samples = struct.unpack("<%df" % (len(audio) // 4), audio)
        for v in samples:
            if not math.isfinite(v):
                raise ValueError(f"{path}: non-finite float sample")
            av = abs(v)
            if av > peak:
                peak = av
            sum_sq += v * v
            count += 1
    elif bits == 16:
        samples = struct.unpack("<%dh" % (len(audio) // 2), audio)
        for v in samples:
            fv = v / 32768.0
            av = abs(fv)
            if av > peak:
                peak = av
            sum_sq += fv * fv
            count += 1
    elif bits == 24:
        for i in range(0, len(audio), 3):
            raw = audio[i] | (audio[i + 1] << 8) | (audio[i + 2] << 16)
            if raw & 0x800000:
                raw -= 0x1000000
            fv = raw / 8388608.0
            av = abs(fv)
            if av > peak:
                peak = av
            sum_sq += fv * fv
            count += 1
    else:  # PCM 32-bit
        samples = struct.unpack("<%di" % (len(audio) // 4), audio)
        for v in samples:
            fv = v / 2147483648.0
            av = abs(fv)
            if av > peak:
                peak = av
            sum_sq += fv * fv
            count += 1
    if not math.isfinite(sum_sq) or not math.isfinite(peak):
        raise ValueError(f"{path}: non-finite signal energy")
    duration = frames / float(fmt["rate"])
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
        "data_bytes": data_chunk_size,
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
    parser.add_argument("--max-peak", type=float)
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
    if args.max_peak is not None and info["peak"] > args.max_peak:
        errors.append(f"peak {info['peak']:.4f} > {args.max_peak}")
    if errors:
        print("FAIL " + "; ".join(errors), file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
