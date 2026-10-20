"""
AstraTTS Audio QA & Diagnostic Tool
Physical signal metrics, F0 prosody extraction, Mel-spectrogram visualization,
wideband 48kHz verification, and V2-vs-V5 differential acoustic comparison.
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

# Ensure console handles UTF-8 paths and text on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_mel_params(sr: int) -> dict:
    """
    Returns Mel-spectrogram configuration based on sample rate.
    - 48kHz (GSV v5): n_mels=100, fmax=24000, hop_length=512, n_fft=2048
    - 32kHz (GSV v2/v3): n_mels=128, fmax=16000, hop_length=640, n_fft=2048
    - Lower/Other (e.g. 16kHz): n_mels=80, fmax=sr//2, hop_length=256, n_fft=1024
    """
    if sr >= 44100:
        return {
            "n_mels": 100,
            "fmax": min(24000, sr // 2),
            "hop_length": 512,
            "n_fft": 2048,
        }
    elif sr >= 28000:
        return {
            "n_mels": 128,
            "fmax": min(16000, sr // 2),
            "hop_length": 640,
            "n_fft": 2048,
        }
    else:
        return {
            "n_mels": 80,
            "fmax": sr // 2,
            "hop_length": 256,
            "n_fft": 1024,
        }


def compute_mel_spectrogram(mono: np.ndarray, sr: int, params: dict = None):
    """
    Computes linear power Mel-spectrogram and dB-scaled power Mel-spectrogram.
    """
    if params is None:
        params = get_mel_params(sr)
    S = librosa.feature.melspectrogram(
        y=mono,
        sr=sr,
        n_fft=params["n_fft"],
        hop_length=params["hop_length"],
        n_mels=params["n_mels"],
        fmax=params["fmax"],
    )
    S_dB = librosa.power_to_db(S, ref=np.max)
    return S, S_dB, params


def analyze_audio(file_path: str, extract_f0: bool = True, hf_threshold_db: float = -60.0):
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
    duration = total_samples / sr if sr > 0 else 0.0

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

    # 3. F0 Extraction via pyin (consistent ~10ms frame hop)
    f0_stats = {}
    f0_series = None
    times_series = None
    if extract_f0 and total_samples > sr * 0.1:
        try:
            hop_len = max(64, int(sr * 0.01))
            frame_len = 2048 if sr <= 32000 else 2048
            f0, voiced_flag, voiced_probs = librosa.pyin(
                mono,
                fmin=librosa.note_to_hz("C2"),  # ~65 Hz
                fmax=librosa.note_to_hz("C6"),  # ~1046 Hz
                sr=sr,
                frame_length=frame_len,
                hop_length=hop_len,
            )
            times = librosa.times_like(f0, sr=sr, hop_length=hop_len)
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

    # 4. Spectral Analysis & Wideband 48kHz Frequency Content
    n_fft = 2048 if sr >= 24000 else 1024
    stft_hop = 512 if sr >= 44100 else (640 if sr >= 28000 else 256)
    spectral_centroid_hz = 0.0
    spectral_rolloff_85_hz = 0.0
    spectral_rolloff_95_hz = 0.0
    spectral_bandwidth_hz = 0.0
    e_low = 0.0
    e_high = 0.0
    hf_energy_ratio = 0.0
    hf_energy_ratio_db = None
    hf_energy_percent = 0.0
    is_valid_48k_wideband = False if sr >= 48000 else None

    if total_samples > 0:
        try:
            stft = librosa.stft(mono, n_fft=n_fft, hop_length=stft_hop)
            mag = np.abs(stft)
            power = mag ** 2
            freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

            # Spectral features
            sc = librosa.feature.spectral_centroid(S=mag, sr=sr)
            r85 = librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.85)
            r95 = librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.95)
            bw = librosa.feature.spectral_bandwidth(S=mag, sr=sr)

            spectral_centroid_hz = round(float(np.mean(sc)), 2)
            spectral_rolloff_85_hz = round(float(np.mean(r85)), 2)
            spectral_rolloff_95_hz = round(float(np.mean(r95)), 2)
            spectral_bandwidth_hz = round(float(np.mean(bw)), 2)

            # Frequency band energy: [0, 16kHz] vs [16kHz, 24kHz]
            low_mask = (freqs >= 0) & (freqs < 16000)
            high_mask = (freqs >= 16000) & (freqs <= 24000)

            e_low = float(np.sum(power[low_mask, :]))
            e_high = float(np.sum(power[high_mask, :])) if sr > 32000 else 0.0

            if sr > 32000:
                ratio = e_high / (e_low + 1e-12)
                ratio_db = 10.0 * np.log10(ratio + 1e-12)
                pct = (e_high / (e_low + e_high + 1e-12)) * 100.0
                hf_energy_ratio = round(float(ratio), 8)
                hf_energy_ratio_db = round(float(ratio_db), 2)
                hf_energy_percent = round(float(pct), 4)

                if sr == 48000:
                    is_wideband = (ratio_db >= hf_threshold_db) and (peak_dbfs > -60.0)
                    is_valid_48k_wideband = bool(is_wideband)
            else:
                is_valid_48k_wideband = False
        except Exception:
            pass

    result = {
        "file": str(path.resolve()),
        "sample_rate": sr,
        "nyquist_hz": sr / 2.0,
        "channels": channels,
        "duration_sec": round(duration, 3),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "dc_offset": round(dc_offset, 6),
        "clipping_ratio_percent": round(clipping_ratio, 4),
        "head_silence_sec": round(head_silence_sec, 3),
        "tail_silence_sec": round(tail_silence_sec, 3),
        "spectral_centroid_hz": spectral_centroid_hz,
        "spectral_rolloff_85_hz": spectral_rolloff_85_hz,
        "spectral_rolloff_95_hz": spectral_rolloff_95_hz,
        "spectral_bandwidth_hz": spectral_bandwidth_hz,
        "energy_0_16k": round(e_low, 4),
        "energy_16k_24k": round(e_high, 4),
        "hf_energy_ratio": hf_energy_ratio,
        "hf_energy_ratio_db": hf_energy_ratio_db,
        "hf_energy_percent": hf_energy_percent,
        "is_valid_48k_wideband": is_valid_48k_wideband,
        "f0": f0_stats,
        "_mono": mono,
        "_sr": sr,
        "_f0_series": f0_series,
        "_times_series": times_series
    }
    return result


def check_48k_audio(file_path: str, threshold_db: float = -60.0):
    """
    Explicitly checks whether a given audio file is legitimate 48kHz wideband audio.
    Distinguishes true 48kHz (energy in [16kHz, 24kHz] band) from upsampled 32kHz or low-pass filtered audio.
    Returns (is_valid: bool, reason: str, metrics: dict).
    """
    res = analyze_audio(file_path, extract_f0=False, hf_threshold_db=threshold_db)
    sr = res["sample_rate"]
    peak_dbfs = res["peak_dbfs"]
    hf_db = res.get("hf_energy_ratio_db")
    r95 = res.get("spectral_rolloff_95_hz", 0.0)
    centroid = res.get("spectral_centroid_hz", 0.0)
    fname = Path(file_path).name

    if sr != 48000:
        msg = f"[WARNING] {fname}: Sample rate is {sr} Hz (expected 48000 Hz). Not 48kHz audio."
        return False, msg, res

    if peak_dbfs <= -60.0:
        msg = f"[WARNING] {fname}: File is near-silent (peak: {peak_dbfs:.2f} dBFS). Cannot verify wideband content."
        return False, msg, res

    if hf_db is None or hf_db < threshold_db:
        hf_str = f"{hf_db:.2f} dB" if hf_db is not None else "None"
        msg = (
            f"[WARNING] {fname}: Bandlimited audio detected (<16kHz). "
            f"Appears to be upsampled 32kHz or low-pass filtered! "
            f"(HF [16k-24k] Energy Ratio: {hf_str} < threshold {threshold_db:.2f} dB, 95% Rolloff: {r95:.1f} Hz)"
        )
        return False, msg, res

    msg = (
        f"[PASS] {fname}: Legitimate 48kHz wideband audio verified. "
        f"(HF [16k-24k] Energy Ratio: {hf_db:.2f} dB >= {threshold_db:.2f} dB, "
        f"95% Rolloff: {r95:.1f} Hz, Centroid: {centroid:.1f} Hz)"
    )
    return True, msg, res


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
    axes[0].set_title(
        f"Waveform: {Path(metrics['file']).name} "
        f"(Dur: {metrics['duration_sec']}s, SR: {sr}Hz, Peak: {metrics['peak_dbfs']} dBFS, RMS: {metrics['rms_dbfs']} dBFS)"
    )
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylim(-1.05, 1.05)

    # 2. Mel-Spectrogram + F0
    S, S_dB, mel_params = compute_mel_spectrogram(mono, sr)
    img = librosa.display.specshow(
        S_dB,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=mel_params["hop_length"],
        fmax=mel_params["fmax"],
        ax=axes[1],
        cmap="magma",
    )
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    if f0 is not None and times is not None:
        ax2 = axes[1].twinx()
        ax2.plot(times, f0, label="F0 Contour", color="#00FFCC", linewidth=1.8)
        ax2.set_ylabel("F0 (Hz)", color="#00FFCC")
        ax2.tick_params(axis="y", labelcolor="#00FFCC")
        mean_f0 = metrics.get("f0", {}).get("f0_mean_hz", 0)
        ax2.set_ylim(40, max(500, mean_f0 * 2 if mean_f0 else 500))

    spectral_info = []
    if "spectral_centroid_hz" in metrics:
        spectral_info.append(f"Centroid: {metrics['spectral_centroid_hz']:.0f}Hz")
    if "spectral_rolloff_95_hz" in metrics:
        spectral_info.append(f"95% Rolloff: {metrics['spectral_rolloff_95_hz']:.0f}Hz")
    if metrics.get("hf_energy_ratio_db") is not None:
        spectral_info.append(f"HF[16k-24k]: {metrics['hf_energy_ratio_db']:.1f}dB")

    title_suffix = f" | {', '.join(spectral_info)}" if spectral_info else ""
    axes[1].set_title(
        f"Mel-Spectrogram ({sr}Hz, {mel_params['n_mels']} mels, fmax={mel_params['fmax']}Hz) & F0 Contour{title_suffix}"
    )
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
    dur1 = m1["duration_sec"]
    dur2 = m2["duration_sec"]
    dur_diff = float(abs(dur1 - dur2))

    # Resample to common sample rate (lower of the two) to evaluate across shared passband
    comp_sr = min(sr1, sr2)
    w1_comp = w1 if sr1 == comp_sr else librosa.resample(w1, orig_sr=sr1, target_sr=comp_sr)
    w2_comp = w2 if sr2 == comp_sr else librosa.resample(w2, orig_sr=sr2, target_sr=comp_sr)

    min_len = min(len(w1_comp), len(w2_comp))
    w1_cut = w1_comp[:min_len]
    w2_cut = w2_comp[:min_len]

    diff_wave = w1_cut - w2_cut
    max_abs_diff = float(np.max(np.abs(diff_wave))) if min_len > 0 else 0.0
    rms_diff = float(np.sqrt(np.mean(diff_wave ** 2))) if min_len > 0 else 0.0
    norm_w1 = float(np.linalg.norm(w1_cut))
    norm_w2 = float(np.linalg.norm(w2_cut))
    cos_sim = float(np.dot(w1_cut, w2_cut) / (norm_w1 * norm_w2 + 1e-9)) if (norm_w1 > 0 and norm_w2 > 0) else 0.0

    # 1. SNR
    sig_power = float(np.sum(w1_cut ** 2))
    noise_power = float(np.sum(diff_wave ** 2))
    if noise_power <= 1e-12:
        snr_db = 100.0
    elif sig_power <= 1e-12:
        snr_db = -100.0
    else:
        snr_db = float(10.0 * np.log10(sig_power / (noise_power + 1e-12)))

    # 2. Spectral Convergence (Frobenius norm ratio)
    n_fft = 2048 if comp_sr >= 24000 else 1024
    hop_length = 512 if comp_sr >= 44100 else (640 if comp_sr >= 28000 else 256)
    if min_len >= n_fft:
        S1 = np.abs(librosa.stft(w1_cut, n_fft=n_fft, hop_length=hop_length))
        S2 = np.abs(librosa.stft(w2_cut, n_fft=n_fft, hop_length=hop_length))
        min_cols = min(S1.shape[1], S2.shape[1])
        S1_cut = S1[:, :min_cols]
        S2_cut = S2[:, :min_cols]
        norm_sc_diff = float(np.linalg.norm(S1_cut - S2_cut, ord="fro"))
        norm_sc_ref = float(np.linalg.norm(S1_cut, ord="fro"))
        spectral_convergence = norm_sc_diff / (norm_sc_ref + 1e-12)
        spectral_convergence_db = float(20.0 * np.log10(spectral_convergence + 1e-12))
    else:
        spectral_convergence = 0.0
        spectral_convergence_db = None

    # 3. F0 Correlation
    f0_1 = m1.get("_f0_series")
    f0_2 = m2.get("_f0_series")
    f0_corr = None
    if f0_1 is not None and f0_2 is not None:
        min_f0 = min(len(f0_1), len(f0_2))
        f1_c = f0_1[:min_f0]
        f2_c = f0_2[:min_f0]
        mask = (~np.isnan(f1_c)) & (~np.isnan(f2_c))
        if np.sum(mask) >= 5:
            v1 = f1_c[mask]
            v2 = f2_c[mask]
            if np.std(v1) > 1e-6 and np.std(v2) > 1e-6:
                f0_corr = float(np.corrcoef(v1, v2)[0, 1])

        # If synchronous correlation lacked sufficient joint voiced frames, try normalized time warping
        if f0_corr is None and np.sum(~np.isnan(f0_1)) >= 5 and np.sum(~np.isnan(f0_2)) >= 5:
            v1_mask = ~np.isnan(f0_1)
            v2_mask = ~np.isnan(f0_2)
            t1_norm = np.linspace(0, 1, len(f0_1))
            t2_norm = np.linspace(0, 1, len(f0_2))
            f2_interp = np.interp(t1_norm, t2_norm[v2_mask], f0_2[v2_mask], left=np.nan, right=np.nan)
            joint_mask = v1_mask & (~np.isnan(f2_interp))
            if np.sum(joint_mask) >= 5:
                j1 = f0_1[joint_mask]
                j2 = f2_interp[joint_mask]
                if np.std(j1) > 1e-6 and np.std(j2) > 1e-6:
                    f0_corr = float(np.corrcoef(j1, j2)[0, 1])

    comparison = {
        "file1": m1["file"],
        "file2": m2["file"],
        "sample_rate1": sr1,
        "sample_rate2": sr2,
        "comparison_sample_rate": comp_sr,
        "duration1_sec": round(dur1, 3),
        "duration2_sec": round(dur2, 3),
        "duration_diff_sec": round(dur_diff, 4),
        "duration_diff_ratio": round(dur_diff / max(dur1, 1e-6), 4),
        "snr_db": round(snr_db, 2),
        "spectral_convergence": round(spectral_convergence, 6),
        "spectral_convergence_db": round(spectral_convergence_db, 2) if spectral_convergence_db is not None else None,
        "f0_correlation": round(f0_corr, 4) if f0_corr is not None else None,
        "cosine_similarity": round(cos_sim, 5),
        "max_abs_diff": round(max_abs_diff, 6),
        "rms_diff": round(rms_diff, 6),
        "f1_mean_f0": m1["f0"].get("f0_mean_hz"),
        "f2_mean_f0": m2["f0"].get("f0_mean_hz"),
        "f1_hf_energy_ratio_db": m1.get("hf_energy_ratio_db"),
        "f2_hf_energy_ratio_db": m2.get("hf_energy_ratio_db"),
        "f1_rolloff_95_hz": m1.get("spectral_rolloff_95_hz"),
        "f2_rolloff_95_hz": m2.get("spectral_rolloff_95_hz"),
    }

    if output_png:
        has_f0 = (f0_1 is not None and f0_2 is not None and np.any(~np.isnan(f0_1)) and np.any(~np.isnan(f0_2)))
        num_subplots = 4 if has_f0 else 3
        fig, axes = plt.subplots(num_subplots, 1, figsize=(11, 2.5 * num_subplots), sharex=False)

        t1 = np.linspace(0, len(w1) / sr1, len(w1))
        axes[0].plot(t1, w1, color="#2563EB", alpha=0.8, linewidth=0.7)
        axes[0].set_ylabel("File 1")
        axes[0].set_title(f"File 1: {Path(file1).name} (SR: {sr1}Hz, Dur: {dur1:.3f}s)")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].set_ylim(-1.05, 1.05)

        t2 = np.linspace(0, len(w2) / sr2, len(w2))
        axes[1].plot(t2, w2, color="#10B981", alpha=0.8, linewidth=0.7)
        axes[1].set_ylabel("File 2")
        axes[1].set_title(f"File 2: {Path(file2).name} (SR: {sr2}Hz, Dur: {dur2:.3f}s)")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].set_ylim(-1.05, 1.05)

        t_diff = np.linspace(0, min_len / comp_sr, min_len)
        axes[2].plot(t_diff, diff_wave, color="#EF4444", alpha=0.8, linewidth=0.7)
        axes[2].set_ylabel("Difference")
        f0_str = f"{f0_corr:.4f}" if f0_corr is not None else "N/A"
        axes[2].set_title(
            f"Waveform Diff @ {comp_sr}Hz (SNR: {snr_db:.2f} dB, SC: {spectral_convergence:.4f}, F0 Corr: {f0_str}, CosSim: {cos_sim:.4f})"
        )
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].set_xlabel("Time (s)")

        if has_f0:
            times1 = m1.get("_times_series")
            times2 = m2.get("_times_series")
            if times1 is not None:
                axes[3].plot(times1, f0_1, color="#2563EB", label=f"File 1 ({Path(file1).stem[:15]})", linewidth=1.5)
            if times2 is not None:
                axes[3].plot(times2, f0_2, color="#10B981", linestyle="--", label=f"File 2 ({Path(file2).stem[:15]})", linewidth=1.5)
            axes[3].set_ylabel("F0 (Hz)")
            axes[3].set_title(f"F0 Contour Comparison (Pearson r = {f0_str})")
            axes[3].grid(True, linestyle="--", alpha=0.5)
            axes[3].legend(loc="upper right")
            axes[3].set_xlabel("Time (s)")

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_png), exist_ok=True)
        plt.savefig(output_png, dpi=150)
        plt.close()

    return comparison


def main():
    parser = argparse.ArgumentParser(description="AstraTTS Audio Quality & Diagnostic QA for GSV v5 & v2")
    parser.add_argument("wav_file", nargs="?", default=None, help="Optional WAV file path (convenience positional argument)")
    parser.add_argument("--file", type=str, help="Path to single WAV file")
    parser.add_argument("--dir", type=str, help="Directory containing WAV files")
    parser.add_argument("--compare", nargs=2, metavar=("FILE1", "FILE2"), help="Compare two WAV files (SNR, spectral convergence, duration difference, F0 correlation)")
    parser.add_argument(
        "--check_48k",
        nargs="?",
        const=True,
        default=False,
        metavar="FILE",
        help="Explicitly check whether a given audio file is legitimate 48kHz wideband audio (exits 0 if valid wideband, or logs warning if bandlimited <16kHz)",
    )
    parser.add_argument(
        "--hf-threshold-db",
        type=float,
        default=-60.0,
        help="HF [16k-24k] energy ratio threshold in dB for --check_48k (default: -60.0 dB)",
    )
    parser.add_argument("--output-dir", type=str, default="test_outputs/qa_reports", help="Output directory")
    parser.add_argument("--plot", action="store_true", help="Generate spectrogram & waveform plots")
    parser.add_argument("--no-f0", action="store_true", help="Skip F0 prosody extraction for faster processing")

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        f1, f2 = args.compare
        png_path = str(out_dir / "comparison.png") if args.plot else None
        res = compare_audio(f1, f2, png_path)
        print("\n=== Audio Comparison Result ===")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n--- Differential Summary ---")
        print(f"  Files: {Path(f1).name} ({res['sample_rate1']}Hz) vs {Path(f2).name} ({res['sample_rate2']}Hz)")
        print(f"  Duration: {res['duration1_sec']}s vs {res['duration2_sec']}s (Δ={res['duration_diff_sec']}s, {res['duration_diff_ratio']*100:.1f}%)")
        print(f"  Evaluated @: {res['comparison_sample_rate']}Hz")
        print(f"  Waveform SNR: {res['snr_db']} dB")
        print(f"  Spectral Convergence: {res['spectral_convergence']} ({res['spectral_convergence_db']} dB)")
        f0_str = f"{res['f0_correlation']:.4f}" if res['f0_correlation'] is not None else "N/A"
        print(f"  F0 Pearson Correlation: {f0_str}")
        print(f"  Cosine Similarity: {res['cosine_similarity']} | Max |Δ|: {res['max_abs_diff']} | RMS Δ: {res['rms_diff']}")
        if png_path:
            print(f"  Comparison plot saved to: {png_path}")
        return

    # Check 48k mode
    if args.check_48k is not False:
        targets = []
        if isinstance(args.check_48k, str):
            targets.append(args.check_48k)
        elif args.file:
            targets.append(args.file)
        elif args.wav_file:
            targets.append(args.wav_file)
        elif args.dir:
            targets.extend(str(p) for p in Path(args.dir).glob("*.wav"))

        if not targets:
            print("[ERROR] No target audio file specified for --check_48k.")
            parser.print_help()
            sys.exit(1)

        print(f"\nChecking 48kHz wideband status for {len(targets)} file(s) (HF threshold: {args.hf_threshold_db:.1f} dB)...")
        all_passed = True
        for path in targets:
            is_valid, msg, res = check_48k_audio(path, threshold_db=args.hf_threshold_db)
            print(msg)
            if not is_valid:
                all_passed = False

            if args.plot:
                png_name = f"{Path(path).stem}_qa.png"
                png_dest = str(out_dir / png_name)
                plot_qa_figure(res, png_dest)
                print(f"  Spectrogram saved: {png_dest}")

        if all_passed:
            print("\n[SUCCESS] All checked audio files are verified legitimate 48kHz wideband audio.")
            sys.exit(0)
        else:
            print("\n[FAILED] One or more audio files failed 48kHz wideband verification.")
            sys.exit(1)

    # Standard analysis mode
    targets = []
    if args.file:
        targets.append(args.file)
    elif args.wav_file:
        targets.append(args.wav_file)
    elif args.dir:
        targets.extend(str(p) for p in Path(args.dir).glob("*.wav"))

    if not targets:
        parser.print_help()
        sys.exit(1)

    all_results = []
    print(f"\nAnalyzing {len(targets)} audio file(s)...")
    for path in targets:
        res = analyze_audio(path, extract_f0=not args.no_f0, hf_threshold_db=args.hf_threshold_db)
        # remove raw arrays from JSON dump
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        all_results.append(clean)

        f0_info = clean.get("f0", {})
        mean_f0 = f0_info.get("f0_mean_hz", "N/A")
        if isinstance(mean_f0, float):
            mean_f0 = f"{mean_f0:.1f} Hz"

        print(f"\n--- {Path(path).name} ---")
        print(f"  Duration: {clean['duration_sec']}s | SR: {clean['sample_rate']}Hz (Nyquist: {clean['nyquist_hz']}Hz)")
        print(f"  Peak: {clean['peak_dbfs']} dBFS | RMS: {clean['rms_dbfs']} dBFS | Clipping: {clean['clipping_ratio_percent']}% | DC: {clean['dc_offset']}")
        print(f"  Silence: head={clean['head_silence_sec']}s, tail={clean['tail_silence_sec']}s | Mean F0: {mean_f0}")
        print(f"  Centroid: {clean['spectral_centroid_hz']} Hz | 85% Rolloff: {clean['spectral_rolloff_85_hz']} Hz | 95% Rolloff: {clean['spectral_rolloff_95_hz']} Hz | Bandwidth: {clean['spectral_bandwidth_hz']} Hz")

        if clean["sample_rate"] > 32000:
            hf_db_str = f"{clean['hf_energy_ratio_db']:.2f} dB" if clean['hf_energy_ratio_db'] is not None else "N/A"
            print(f"  HF [16k-24k] Energy: {clean['energy_16k_24k']} (vs LF [0-16k]: {clean['energy_0_16k']}) | Ratio: {hf_db_str} ({clean['hf_energy_percent']}%)")
            wb_status = "PASSED (Valid 48k Wideband)" if clean.get("is_valid_48k_wideband") else "FAILED (Bandlimited <16kHz or not 48kHz)"
            print(f"  48kHz Wideband Verification: {wb_status}")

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
