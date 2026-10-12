"""
AstraTTS Audio QA & Diagnostic Tool
Physical signal metrics, F0 prosody extraction, Mel-spectrogram visualization, and ASR/diff testing.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import librosa


def analyze_audio(file_path: str, extract_f0: bool = True):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # Load audio via soundfile
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        # Convert multi-channel to mono for analysis
        mono = np.mean(data, axis=1)
        channels = data.shape[1]
    else:
        mono = data
        channels = 1

    total_samples = len(mono)
    duration = total_samples / sr

    # 1. Physical signal properties
    peak_linear = float(np.max(np.abs(mono))) if total_samples > 0 else 0.0
    peak_dbfs = 20.0 * np.log10(peak_linear + 1e-9)

    rms_linear = float(np.sqrt(np.mean(mono ** 2))) if total_samples > 0 else 0.0
    rms_dbfs = 20.0 * np.log10(rms_linear + 1e-9)

    dc_offset = float(np.mean(mono)) if total_samples > 0 else 0.0
    clipping_count = int(np.sum(np.abs(mono) >= 0.999))
    clipping_ratio = (clipping_count / total_samples) * 100.0 if total_samples > 0 else 0.0

    # 2. Silence detection at head and tail (threshold: -40 dBFS, i.e. 10^(-2) = 0.01)
    silence_thresh = 10.0 ** (-40.0 / 20.0)
    non_silent = np.where(np.abs(mono) > silence_thresh)[0]
    if len(non_silent) > 0:
        head_silence_sec = non_silent[0] / sr
        tail_silence_sec = (total_samples - 1 - non_silent[-1]) / sr
    else:
        head_silence_sec = duration
        tail_silence_sec = 0.0

    # 3. F0 Extraction via pyin
    f0_stats = {}
    f0_series = None
    times_series = None
    if extract_f0 and total_samples > sr * 0.1:
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                mono,
                fmin=librosa.note_to_hz("C2"),  # ~65 Hz
                fmax=librosa.note_to_hz("C6"),  # ~1046 Hz
                sr=sr,
                frame_length=2048,
                hop_length=256
            )
            times = librosa.times_like(f0, sr=sr, hop_length=256)
            valid_f0 = f0[~np.isnan(f0)]
            if len(valid_f0) > 0:
                f0_stats = {
                    "voiced_ratio": float(len(valid_f0) / len(f0)),
                    "f0_mean_hz": float(np.mean(valid_f0)),
                    "f0_median_hz": float(np.median(valid_f0)),
                    "f0_std_hz": float(np.std(valid_f0)),
                    "f0_min_hz": float(np.min(valid_f0)),
                    "f0_max_hz": float(np.max(valid_f0)),
                    "pitch_range_semitones": float(12.0 * np.log2((np.max(valid_f0) + 1e-5) / (np.min(valid_f0) + 1e-5)))
                }
                f0_series = f0
                times_series = times
        except Exception as e:
            f0_stats["f0_error"] = str(e)

    result = {
        "file": str(path.resolve()),
        "sample_rate": sr,
        "channels": channels,
        "duration_sec": round(duration, 3),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "dc_offset": round(dc_offset, 6),
        "clipping_ratio_percent": round(clipping_ratio, 4),
        "head_silence_sec": round(head_silence_sec, 3),
        "tail_silence_sec": round(tail_silence_sec, 3),
        "f0": f0_stats,
        "_mono": mono,
        "_sr": sr,
        "_f0_series": f0_series,
        "_times_series": times_series
    }
    return result


def plot_qa_figure(metrics: dict, output_path: str):
    mono = metrics["_mono"]
    sr = metrics["_sr"]
    f0 = metrics.get("_f0_series")
    times = metrics.get("_times_series")
    time_axis = np.linspace(0, len(mono) / sr, len(mono))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # 1. Waveform
    axes[0].plot(time_axis, mono, color="#2563EB", alpha=0.8, linewidth=0.7)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"Waveform: {Path(metrics['file']).name} (Dur: {metrics['duration_sec']}s, Peak: {metrics['peak_dbfs']} dBFS)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylim(-1.05, 1.05)

    # 2. Mel-Spectrogram + F0
    S = librosa.feature.melspectrogram(y=mono, sr=sr, n_fft=1024, hop_length=256, n_mels=80)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, hop_length=256, ax=axes[1], cmap="magma")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    if f0 is not None and times is not None:
        ax2 = axes[1].twinx()
        ax2.plot(times, f0, label="F0 Contour", color="#00FFCC", linewidth=1.8)
        ax2.set_ylabel("F0 (Hz)", color="#00FFCC")
        ax2.tick_params(axis="y", labelcolor="#00FFCC")
        mean_f0 = metrics["f0"].get("f0_mean_hz", 0)
        ax2.set_ylim(40, max(500, mean_f0 * 2))

    axes[1].set_title("Mel-Spectrogram & F0 Contour")
    axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def compare_audio(file1: str, file2: str, output_png: str = None):
    m1 = analyze_audio(file1, extract_f0=True)
    m2 = analyze_audio(file2, extract_f0=True)

    w1, sr1 = m1["_mono"], m1["_sr"]
    w2, sr2 = m2["_mono"], m2["_sr"]

    min_len = min(len(w1), len(w2))
    w1_cut = w1[:min_len]
    w2_cut = w2[:min_len]

    diff_wave = w1_cut - w2_cut
    max_abs_diff = float(np.max(np.abs(diff_wave)))
    rms_diff = float(np.sqrt(np.mean(diff_wave ** 2)))
    norm_w1 = np.linalg.norm(w1_cut)
    norm_w2 = np.linalg.norm(w2_cut)
    cos_sim = float(np.dot(w1_cut, w2_cut) / (norm_w1 * norm_w2 + 1e-9))

    comparison = {
        "file1": m1["file"],
        "file2": m2["file"],
        "duration1": m1["duration_sec"],
        "duration2": m2["duration_sec"],
        "max_abs_diff": round(max_abs_diff, 6),
        "rms_diff": round(rms_diff, 6),
        "cosine_similarity": round(cos_sim, 5),
        "f1_mean_f0": m1["f0"].get("f0_mean_hz"),
        "f2_mean_f0": m2["f0"].get("f0_mean_hz"),
    }

    if output_png:
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        t = np.linspace(0, min_len / sr1, min_len)
        axes[0].plot(t, w1_cut, color="#2563EB", alpha=0.8, label=Path(file1).name)
        axes[0].set_ylabel("File 1")
        axes[0].set_title(f"Audio 1: {Path(file1).name}")
        axes[0].grid(True, linestyle="--", alpha=0.5)

        axes[1].plot(t, w2_cut, color="#10B981", alpha=0.8, label=Path(file2).name)
        axes[1].set_ylabel("File 2")
        axes[1].set_title(f"Audio 2: {Path(file2).name}")
        axes[1].grid(True, linestyle="--", alpha=0.5)

        axes[2].plot(t, diff_wave, color="#EF4444", alpha=0.8, label="Diff (A - B)")
        axes[2].set_ylabel("Difference")
        axes[2].set_title(f"Diff Waveform (Max|Δ|={max_abs_diff:.5f}, RMS Δ={rms_diff:.5f}, CosSim={cos_sim:.5f})")
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].set_xlabel("Time (s)")

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_png), exist_ok=True)
        plt.savefig(output_png, dpi=150)
        plt.close()

    return comparison


def main():
    parser = argparse.ArgumentParser(description="AstraTTS Audio Quality & Diagnostic QA")
    parser.add_argument("--file", type=str, help="Path to single WAV file")
    parser.add_argument("--dir", type=str, help="Directory containing WAV files")
    parser.add_argument("--compare", nargs=2, metavar=("FILE1", "FILE2"), help="Compare two WAV files")
    parser.add_argument("--output-dir", type=str, default="test_outputs/qa_reports", help="Output directory")
    parser.add_argument("--plot", action="store_true", help="Generate spectrogram & waveform plots")

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        f1, f2 = args.compare
        png_path = str(out_dir / "comparison.png") if args.plot else None
        res = compare_audio(f1, f2, png_path)
        print("\n=== Audio Comparison Result ===")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if png_path:
            print(f"Comparison plot saved to: {png_path}")
        return

    targets = []
    if args.file:
        targets.append(args.file)
    elif args.dir:
        targets.extend(str(p) for p in Path(args.dir).glob("*.wav"))

    if not targets:
        parser.print_help()
        sys.exit(1)

    all_results = []
    print(f"\nAnalyzing {len(targets)} audio file(s)...")
    for path in targets:
        res = analyze_audio(path, extract_f0=True)
        # remove raw arrays from JSON dump
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        all_results.append(clean)

        f0_info = clean.get("f0", {})
        mean_f0 = f0_info.get("f0_mean_hz", "N/A")
        if isinstance(mean_f0, float):
            mean_f0 = f"{mean_f0:.1f} Hz"

        print(f"\n--- {Path(path).name} ---")
        print(f"  Duration: {clean['duration_sec']}s | SR: {clean['sample_rate']}Hz | Peak: {clean['peak_dbfs']} dBFS | RMS: {clean['rms_dbfs']} dBFS")
        print(f"  Clipping: {clean['clipping_ratio_percent']}% | DC Offset: {clean['dc_offset']} | Mean F0: {mean_f0}")

        if args.plot:
            png_name = f"{Path(path).stem}_spec.png"
            png_dest = str(out_dir / png_name)
            plot_qa_figure(res, png_dest)
            print(f"  Spectrogram saved: {png_dest}")

    summary_file = out_dir / "qa_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nQA Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()