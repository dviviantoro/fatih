//! Characterizes how `webrtc-vad` behaves on real speech, clean and noisy,
//! across its four aggressiveness modes. Needs `whisper.cpp`'s `jfk.wav`
//! sample, so `#[ignore]`d by default per this repo's convention for tests
//! depending on files outside the repo.
//!
//! This exists because picking a `VadMode` by intuition went wrong twice:
//! `Aggressive` silently failed to register far-field speech (the wake word
//! fired but nothing the user said afterwards was ever captured), and
//! `Quality` went too far the other way — ambient room noise reads as
//! continuous speech, so the utterance never accumulates the trailing
//! silence needed to end, and the loop hangs mid-utterance. Run with
//! `cargo test -p vad --test real_speech_behaviour -- --ignored --nocapture`.

use vad::{f32_to_i16_frame, VadGate, VadMode, FRAME_SAMPLES};

const JFK_WAV: &str = "/home/nvidia/Project/whisper.cpp/samples/jfk.wav";

fn load_wav_f32(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    reader
        .samples::<i16>()
        .map(|s| s.expect("sample") as f32 / i16::MAX as f32)
        .collect()
}

fn rms(frame: &[f32]) -> f32 {
    (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt()
}

/// Fraction of frames each mode calls "speech", plus the RMS distribution —
/// the numbers that should drive the mode/threshold choice.
fn report(label: &str, samples: &[f32]) {
    println!("\n=== {label} ===");
    let frames: Vec<&[f32]> = samples.chunks_exact(FRAME_SAMPLES).collect();

    let mut energies: Vec<f32> = frames.iter().map(|f| rms(f)).collect();
    energies.sort_by(f32::total_cmp);
    let pct = |p: f32| energies[((energies.len() as f32 - 1.0) * p) as usize];
    println!(
        "frames={} rms p05={:.5} p25={:.5} p50={:.5} p75={:.5} p95={:.5}",
        frames.len(),
        pct(0.05),
        pct(0.25),
        pct(0.50),
        pct(0.75),
        pct(0.95),
    );

    for (name, mode) in [
        ("Quality", VadMode::Quality),
        ("LowBitrate", VadMode::LowBitrate),
        ("Aggressive", VadMode::Aggressive),
        ("VeryAggressive", VadMode::VeryAggressive),
    ] {
        let mut gate = VadGate::new(mode);
        let speech = frames
            .iter()
            .filter(|f| gate.is_speech(&f32_to_i16_frame(f)).unwrap_or(false))
            .count();
        println!(
            "  {name:>15}: speech {:>4}/{:<4} ({:>5.1}%)",
            speech,
            frames.len(),
            100.0 * speech as f32 / frames.len() as f32
        );
    }
}

/// Deterministic pseudo-noise (no `rand` dependency) at a given amplitude.
fn add_noise(samples: &[f32], amplitude: f32) -> Vec<f32> {
    let mut state: u32 = 0x1234_5678;
    samples
        .iter()
        .map(|s| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (state >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0;
            (s + n * amplitude).clamp(-1.0, 1.0)
        })
        .collect()
}

/// Simulates a far-field mic: quiet speech riding on top of room noise.
fn attenuate(samples: &[f32], gain: f32) -> Vec<f32> {
    samples.iter().map(|s| s * gain).collect()
}

#[test]
#[ignore]
fn characterize_vad_modes_on_real_speech() {
    let clean = load_wav_f32(JFK_WAV);
    report("clean speech (close mic)", &clean);
    report("quiet speech (far mic, 0.15x)", &attenuate(&clean, 0.15));
    report("speech + room noise (0.02)", &add_noise(&clean, 0.02));
    report(
        "quiet speech + room noise (0.15x + 0.02)",
        &add_noise(&attenuate(&clean, 0.15), 0.02),
    );
    report("pure room noise, no speech (0.02)", &add_noise(&vec![0.0; clean.len()], 0.02));
    report("near-silence (0.001)", &add_noise(&vec![0.0; clean.len()], 0.001));
}
