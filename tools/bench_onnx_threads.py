"""一次性实验：cfm_step / vocoder 的线程数与 spin 配置对比。"""
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort

MEL, FEA = 100, 512


def bench(path, outname, feed, threads, spin, opt=1, iters=5):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = {
        0: ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        1: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        2: ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[opt]
    if threads:
        so.intra_op_num_threads = threads
    so.add_session_config_entry("session.intra_op.allow_spinning", spin)
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    for _ in range(2):
        s.run([outname], feed)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        s.run([outname], feed)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    rng = np.random.default_rng(7)

    for graph, frames, outname, key in (("cfm_step", 860, "velocity", "velocity"),
                                        ("vocoder_48k", 440, "audio", "mel")):
        if graph == "cfm_step":
            T = frames
            feed = {
                "x": (rng.standard_normal((1, MEL, T)) * 0.875).astype(np.float32),
                "prompt_x": (rng.standard_normal((1, MEL, T)) * 0.4).astype(np.float32),
                "t": np.array([0.5], np.float32),
                "condition": rng.standard_normal((1, T, FEA)).astype(np.float32),
            }
        else:
            feed = {"mel": rng.standard_normal((1, MEL, frames)).astype(np.float32)}

        path = rf"resources\models_v2\v5turbo\{graph}.onnx"
        print(f"\n{graph} frames={frames}")
        best = None
        for thr in (0, 4, 8, 12, 18):
            for spin in ("0", "1"):
                ms = bench(path, outname, feed, thr, spin)
                mark = ""
                if best is None or ms < best[0]:
                    best = (ms, thr, spin)
                    mark = " *"
                print(f"  threads={thr:2d} spin={spin}  {ms:8.1f} ms{mark}")
        print(f"  best: {best[0]:.1f} ms (threads={best[1]}, spin={best[2]})")


if __name__ == "__main__":
    sys.exit(main())
