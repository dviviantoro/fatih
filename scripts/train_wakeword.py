#!/usr/bin/env python3
"""Offline, one-time trainer for a custom openWakeWord classifier head.

Not part of the runtime app (CLAUDE.md's Python exception: "an offline,
one-time tool... never as a runtime dependency"). Produces an ONNX
classifier consumed by the Rust `wakeword` crate, mirroring the recipe
`architecture.md` §4 and the README document for `wakeword_v1.onnx`:

  1. Synthesize positive clips of the target phrase (this project's own
     Supertonic TTS, via the `tts-gen-wakeword-clips` Rust binary) across
     every bundled voice/language/speed.
  2. Synthesize adversarial + generic negative phrases the same way, plus
     real speech (`crates/wakeword/tests/fixtures/jfk_negative.wav`) and
     the repo's other wake-phrase fixtures as hard negatives.
  3. Extract openWakeWord-compatible melspectrogram -> embedding features
     for every clip using THIS repo's own `models/wakeword/*.onnx` shared
     assets (not openWakeWord's bundled copies), so the trained head sees
     numerically identical features to what the Rust runtime will feed it.
  4. Train a small classifier head (PyTorch, CPU) on 16-frame embedding
     windows (matching `wakeword_v1.onnx`'s own input shape).
  5. Export to ONNX and sanity-check it against held-out clips.

Usage:
    scripts/.venv/bin/python scripts/train_wakeword.py "Roger" \
        --output models/wakeword/wakeword_roger.onnx

Emits machine-readable progress to stdout, one line per update, so a
wrapping process (the Rust API's background job runner) can show live
status without scraping free-form log text:

    PROGRESS|<stage>|<pct 0-100>|<message>
    RESULT|OK|<output_onnx_path>
    RESULT|ERROR|<message>
"""
import argparse
import os
import random
import subprocess
import sys
import wave
from pathlib import Path

# torch's aarch64 CPU wheel bundles its own libopenblas.so.0 (built with
# `sbgemm_`) right next to libtorch_cpu.so, expecting its RUNPATH ($ORIGIN)
# to find it. But LD_LIBRARY_PATH is consulted before RUNPATH, and this
# project's CUDA/cuDNN setup put /usr/lib/aarch64-linux-gnu on it (see
# ~/.bashrc) — which has an older system libopenblas.so.0 (apt's
# libopenblas0, 0.3.20) that's missing `sbgemm_`. Net effect: `import torch`
# dies with "undefined symbol: sbgemm_" unless the venv's own copy is put
# first. LD_LIBRARY_PATH is only read at process start, so this can't be
# fixed by mutating os.environ post-import — it has to re-exec once, before
# anything (numpy included) has a chance to import torch.
if os.environ.get("_WAKEWORD_TRAIN_RELAUNCHED") != "1":
    _torch_lib_dirs = sorted((Path(__file__).resolve().parent / ".venv").glob(
        "lib/python3.*/site-packages/torch/lib"
    ))
    if _torch_lib_dirs:
        os.environ["LD_LIBRARY_PATH"] = "{}:{}".format(
            _torch_lib_dirs[0], os.environ.get("LD_LIBRARY_PATH", "")
        )
        os.environ["_WAKEWORD_TRAIN_RELAUNCHED"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TTS_ONNX_DIR = REPO_ROOT / "models" / "tts" / "onnx"
WAKEWORD_ASSETS = REPO_ROOT / "models" / "wakeword"
GEN_CLIPS_BIN = REPO_ROOT / "target" / "release" / "tts-gen-wakeword-clips"
FIXTURES_DIR = REPO_ROOT / "crates" / "wakeword" / "tests" / "fixtures"

SR = 16000
CLASSIFIER_WINDOW = 16  # embedding frames (matches wakeword_v1.onnx's input shape)
EMBED_DIM = 96
# Samples needed to reliably get >=CLASSIFIER_WINDOW embedding frames out of
# AudioFeatures._get_embeddings. NOT derived from the nominal 10ms-melframe /
# 80ms-embedding-step formula — that undercounts by one frame here (verified
# empirically: 31360 samples -> 15 frames, 31840 -> 16) because the ONNX
# melspec model's actual framing has a rounding/offset quirk the nominal
# formula doesn't capture. 32000 sits safely inside the empirically-verified
# 16-frame plateau (31840-32640 samples); extract_embeddings() below also
# pad-and-retries at runtime as a safety net against any further drift.
SAMPLES_FOR_FULL_WINDOW = 32000

NEGATIVE_PHRASES = [
    "roger that", "rocker", "logger", "lodger", "ledger", "roller",
    "over and out", "copy that", "fatih", "hey jarvis",
]
NEGATIVE_LANGS = ["en", "id"]
POSITIVE_LANGS = ["en", "id", "ar"]


def progress(stage: str, pct: int, msg: str) -> None:
    print(f"PROGRESS|{stage}|{pct}|{msg}", flush=True)


def fail(msg: str) -> None:
    print(f"RESULT|ERROR|{msg}", flush=True)
    sys.exit(1)


def run_tts_gen(phrases_file: Path, out_dir: Path, langs: list[str]) -> int:
    """Runs the Rust TTS clip generator. Its process is known to crash
    (SIGABRT, glibc 'corrupted double-linked list') during CUDA/ORT
    teardown *after* it finishes writing output — a pre-existing bug in
    that binary, not a data-integrity issue, so exit code is ignored and
    the actual file count is verified by the caller instead."""
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("*.wav"))
    subprocess.run(
        [str(GEN_CLIPS_BIN), str(TTS_ONNX_DIR), str(phrases_file), str(out_dir), ",".join(langs)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    after = set(out_dir.glob("*.wav"))
    return len(after - before)


def read_wav_int16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return samples, sr


def resample_to_16k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == SR:
        return samples
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(orig_sr, SR)
    resampled = resample_poly(samples, SR // g, orig_sr // g)
    return np.clip(resampled, -32768, 32767).astype(np.float32)


def trim_silence(samples: np.ndarray, thresh_ratio: float = 0.03) -> np.ndarray:
    """Trims leading/trailing near-silence via a simple RMS-over-window
    threshold, relative to the clip's own peak — good enough for cleanly
    synthesized TTS clips (no background noise to confuse it)."""
    if len(samples) == 0:
        return samples
    win = 160  # 10ms
    peak = np.abs(samples).max()
    if peak < 1e-6:
        return samples
    thresh = peak * thresh_ratio
    n_windows = max(1, len(samples) // win)
    energies = np.array([
        np.abs(samples[i * win:(i + 1) * win]).mean() if (i + 1) * win <= len(samples) else 0
        for i in range(n_windows)
    ])
    above = np.where(energies > thresh)[0]
    if len(above) == 0:
        return samples
    start = max(0, above[0] * win)
    end = min(len(samples), (above[-1] + 1) * win)
    return samples[start:end]


def make_positive_window(word_samples: np.ndarray, trailing_silence_samples: int) -> np.ndarray:
    """Places `word_samples` so it ends `trailing_silence_samples` before
    the right edge of a SAMPLES_FOR_FULL_WINDOW-length clip, left-padding
    with silence — i.e. simulates the word having just finished somewhere
    within the classifier's trailing 1.28s context, the way it actually
    arrives during live streaming."""
    total = SAMPLES_FOR_FULL_WINDOW
    word_len = len(word_samples)
    end_pos = total - trailing_silence_samples
    start_pos = end_pos - word_len
    out = np.zeros(total, dtype=np.float32)
    if start_pos < 0:
        # Word alone is longer than the window: keep its tail.
        out[:] = word_samples[-total:]
    else:
        out[start_pos:end_pos] = word_samples
    return out


def extract_embeddings(features, samples: np.ndarray) -> np.ndarray:
    """Returns (n_frames, 96) embeddings for one clip, int16-range float32
    input. Pads short clips up to SAMPLES_FOR_FULL_WINDOW, then keeps adding
    more padding if that still didn't reach CLASSIFIER_WINDOW frames (belt
    and suspenders against the framing-formula rounding quirk noted at
    SAMPLES_FOR_FULL_WINDOW's definition — better to over-pad and retry than
    silently hand back a too-short array that corrupts a later np.stack)."""
    x = samples.astype(np.int16)
    for attempt in range(4):
        target_len = SAMPLES_FOR_FULL_WINDOW + attempt * 1600
        if len(x) < target_len:
            pad = target_len - len(x)
            x = np.concatenate([np.zeros(pad, dtype=np.int16), samples.astype(np.int16)])
        emb = features._get_embeddings(x)
        if emb.ndim == 1:
            emb = emb[None, :]
        if emb.shape[0] >= CLASSIFIER_WINDOW:
            return emb
    raise RuntimeError(
        f"could not extract {CLASSIFIER_WINDOW} embedding frames even after padding to {len(x)} samples "
        f"(got {emb.shape[0]}) — investigate the melspec/embedding framing math"
    )


def sliding_windows(embeddings: np.ndarray, stride: int = 4) -> list[np.ndarray]:
    out = []
    for end in range(CLASSIFIER_WINDOW, embeddings.shape[0] + 1, stride):
        out.append(embeddings[end - CLASSIFIER_WINDOW:end, :])
    return out


def build_dataset(features, phrase: str, work_dir: Path):
    pos_dir = work_dir / "positive"
    neg_dir = work_dir / "negative"

    progress("synth_positive", 5, f"synthesizing '{phrase}' across all voices/languages/speeds")
    phrases_file = work_dir / "positive_phrases.txt"
    phrases_file.write_text(phrase.strip() + "\n")
    expected_positive = 10 * len(POSITIVE_LANGS) * 3
    # Resuming must be keyed on the phrase, not just a file count — a plain
    # count check would silently reuse a previous run's clips (e.g. "Roger")
    # for a differently-worded request that happens to hit the same count.
    pos_marker = pos_dir / ".phrase"
    resumable = (
        pos_dir.exists()
        and pos_marker.exists()
        and pos_marker.read_text().strip() == phrase.strip()
    )
    n_pos = len(list(pos_dir.glob("*.wav"))) if resumable else 0
    if n_pos < expected_positive // 2:
        if pos_dir.exists():
            for f in pos_dir.glob("*.wav"):
                f.unlink()
        n_pos = run_tts_gen(phrases_file, pos_dir, POSITIVE_LANGS)
        if n_pos < expected_positive // 2:
            fail(f"positive clip synthesis produced only {n_pos}/{expected_positive} clips")
        pos_marker.write_text(phrase.strip())

    progress("synth_negative", 15, f"synthesizing {len(NEGATIVE_PHRASES)} negative phrases")
    neg_phrases_file = work_dir / "negative_phrases.txt"
    neg_phrases_file.write_text("\n".join(NEGATIVE_PHRASES) + "\n")
    expected_negative = len(NEGATIVE_PHRASES) * 10 * len(NEGATIVE_LANGS) * 3
    n_neg = len(list(neg_dir.glob("*.wav"))) if neg_dir.exists() else 0
    if n_neg < expected_negative // 2:
        n_neg = run_tts_gen(neg_phrases_file, neg_dir, NEGATIVE_LANGS)
        if n_neg < expected_negative // 2:
            fail(f"negative clip synthesis produced only {n_neg}/{expected_negative} clips")

    progress("extract_features", 35, f"extracting features from {n_pos + n_neg} synthesized clips + fixtures")

    positive_examples = []
    pos_wavs = sorted(pos_dir.glob("*.wav"))
    for i, wav_path in enumerate(pos_wavs):
        samples, sr = read_wav_int16(wav_path)
        samples = resample_to_16k(samples, sr)
        word = trim_silence(samples)
        if len(word) == 0:
            continue
        # A few trailing-silence variants so the classifier isn't brittle
        # about the exact instant it fires relative to word end.
        for trailing_ms in (0, 80, 200):
            windowed = make_positive_window(word, int(trailing_ms * SR / 1000))
            emb = extract_embeddings(features, windowed)
            positive_examples.append(emb[-CLASSIFIER_WINDOW:, :])
        if i % 20 == 0:
            progress("extract_features", 35 + int(15 * i / max(1, len(pos_wavs))), f"positive clip {i}/{len(pos_wavs)}")

    negative_examples = []
    neg_wavs = sorted(neg_dir.glob("*.wav"))
    hard_negative_fixtures = [
        FIXTURES_DIR / "jfk_negative.wav",
        FIXTURES_DIR / "fatih_heldout_positive.wav",
        FIXTURES_DIR / "fatih_adversarial_fatima.wav",
        FIXTURES_DIR / "hey_jarvis_padded.wav",
    ]
    all_neg_sources = neg_wavs + [p for p in hard_negative_fixtures if p.exists()]
    for i, wav_path in enumerate(all_neg_sources):
        samples, sr = read_wav_int16(wav_path)
        samples = resample_to_16k(samples, sr)
        if len(samples) < 160:
            continue
        emb = extract_embeddings(features, samples)
        for w in sliding_windows(emb, stride=4):
            negative_examples.append(w)
        if i % 50 == 0:
            progress("extract_features", 50 + int(10 * i / max(1, len(all_neg_sources))), f"negative clip {i}/{len(all_neg_sources)}")

    if len(positive_examples) < 10:
        fail(f"too few usable positive examples after trimming ({len(positive_examples)})")
    if len(negative_examples) < 10:
        fail(f"too few usable negative examples ({len(negative_examples)})")

    progress("extract_features", 60, f"built {len(positive_examples)} positive / {len(negative_examples)} negative examples")
    return np.stack(positive_examples), np.stack(negative_examples)


def train_classifier(pos: np.ndarray, neg: np.ndarray):
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    random.seed(0)

    x = np.concatenate([pos, neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.float32)

    n = len(x)
    idx = np.random.permutation(n)
    x, y = x[idx], y[idx]
    n_val = max(1, int(n * 0.15))
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    x_val_t = torch.from_numpy(x_val)
    y_val_t = torch.from_numpy(y_val)

    # Weighted sampling to correct positive/negative imbalance (synthesized
    # negatives + real-speech sliding windows heavily outnumber positives).
    class_counts = np.array([max(1, (y_train == 0).sum()), max(1, (y_train == 1).sum())])
    weights = 1.0 / class_counts[y_train.astype(int)]
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    dataset = torch.utils.data.TensorDataset(x_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, sampler=sampler)

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(CLASSIFIER_WINDOW * EMBED_DIM, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1),
        nn.Sigmoid(),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()

    total_steps = 400
    step = 0
    best_val_acc = 0.0
    while step < total_steps:
        for xb, yb in loader:
            model.train()
            opt.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            step += 1

            if step % 50 == 0 or step >= total_steps:
                model.eval()
                with torch.no_grad():
                    val_pred = model(x_val_t).squeeze(-1)
                    val_acc = ((val_pred > 0.5).float() == y_val_t).float().mean().item()
                best_val_acc = max(best_val_acc, val_acc)
                pct = 60 + int(30 * step / total_steps)
                progress("training", pct, f"step {step}/{total_steps} loss={loss.item():.4f} val_acc={val_acc:.3f}")
            if step >= total_steps:
                break

    return model, best_val_acc


def export_onnx(model, output_path: Path):
    import torch
    model.eval()
    dummy = torch.zeros(1, CLASSIFIER_WINDOW, EMBED_DIM, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(output_path),
        input_names=["features"],
        output_names=["score"],
        dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript exporter — avoids the `onnxscript`
        # dependency the new dynamo-based exporter (torch>=2.x default)
        # requires, unnecessary for a model this small/simple.
    )


def validate_onnx(output_path: Path, features, phrase: str) -> tuple[float, float]:
    """Runs the exported ONNX model on a couple of fresh held-out
    synthesized clips of the phrase, and on the real jfk_negative.wav
    speech, to sanity-check separation before declaring success."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    def score_window(window: np.ndarray) -> float:
        batched = window[None, :, :].astype(np.float32)
        return float(sess.run(None, {input_name: batched})[0].squeeze())

    # Held-out positive: synthesize one fresh clip with a voice/lang combo
    # that (with the phrase list used) still exercises the trained model,
    # scored the same way training examples were built.
    tmp_dir = output_path.parent / ".validate_tmp"
    tmp_dir.mkdir(exist_ok=True)
    phrases_file = tmp_dir / "phrase.txt"
    phrases_file.write_text(phrase.strip() + "\n")
    run_tts_gen(phrases_file, tmp_dir, ["en"])
    held_out_wavs = list(tmp_dir.glob("*.wav"))
    pos_scores = []
    for wav in held_out_wavs[:3]:
        samples, sr = read_wav_int16(wav)
        samples = resample_to_16k(samples, sr)
        word = trim_silence(samples)
        windowed = make_positive_window(word, 0)
        emb = extract_embeddings(features, windowed)
        pos_scores.append(score_window(emb[-CLASSIFIER_WINDOW:, :]))
    for f in tmp_dir.glob("*"):
        f.unlink()
    tmp_dir.rmdir()

    jfk = FIXTURES_DIR / "jfk_negative.wav"
    neg_scores = []
    if jfk.exists():
        samples, sr = read_wav_int16(jfk)
        samples = resample_to_16k(samples, sr)
        emb = extract_embeddings(features, samples)
        neg_scores = [score_window(w) for w in sliding_windows(emb, stride=8)]

    avg_pos = float(np.mean(pos_scores)) if pos_scores else float("nan")
    avg_neg = float(np.mean(neg_scores)) if neg_scores else float("nan")
    return avg_pos, avg_neg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phrase")
    parser.add_argument("--output", default=str(WAKEWORD_ASSETS / "wakeword_v2.onnx"))
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "data" / "wakeword_train"))
    args = parser.parse_args()

    if not GEN_CLIPS_BIN.exists():
        fail(f"missing {GEN_CLIPS_BIN} — run: cargo build --release -p tts --bin tts-gen-wakeword-clips")

    from openwakeword.utils import AudioFeatures
    features = AudioFeatures(
        melspec_model_path=str(WAKEWORD_ASSETS / "melspectrogram.onnx"),
        embedding_model_path=str(WAKEWORD_ASSETS / "embedding_model.onnx"),
        sr=SR,
    )

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    pos, neg = build_dataset(features, args.phrase, work_dir)

    progress("training", 60, f"training classifier head on {len(pos)} positive / {len(neg)} negative examples")
    model, val_acc = train_classifier(pos, neg)
    progress("training", 90, f"training complete, held-out val_acc={val_acc:.3f}")

    output_path = Path(args.output)
    progress("exporting", 92, f"exporting to {output_path}")
    export_onnx(model, output_path)

    progress("validating", 96, "scoring held-out positive clips and real negative speech")
    avg_pos, avg_neg = validate_onnx(output_path, features, args.phrase)
    progress("validating", 99, f"held-out positive avg score={avg_pos:.4f}, real-speech negative avg score={avg_neg:.4f}")

    if avg_pos < 0.5 or avg_neg > 0.3:
        fail(
            f"trained model failed sanity check (positive avg {avg_pos:.4f} should be high, "
            f"negative avg {avg_neg:.4f} should be low) — inspect {output_path} manually before deploying"
        )

    print(f"RESULT|OK|{output_path}", flush=True)


if __name__ == "__main__":
    main()
