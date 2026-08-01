//! Plays a short tone through the configured output device, exercising the
//! real playback path end to end: name-based device selection, the native
//! sample-format branch, and the resample from TTS's rate down to whatever
//! the device wants.
//!
//! `#[ignore]`d because it needs real hardware and makes an audible sound.
//! Run with:
//! `cargo test -p audio --test playback_smoke -- --ignored --nocapture`
//!
//! Exists because playback previously hardcoded an `f32` output stream,
//! which silently worked on HDMI (f32-capable) and failed outright on a USB
//! speaker that only offers S16_LE. A compile check can't catch that — only
//! opening the actual device can.

use std::time::Duration;

use audio::{DeviceSelection, PlaybackQueue};

/// Matches the rate the TTS engine emits, so the resampler is exercised too
/// rather than being a no-op.
const TTS_RATE: u32 = 44_100;

fn tone(seconds: f32, freq: f32, rate: u32) -> Vec<f32> {
    let n = (rate as f32 * seconds) as usize;
    (0..n)
        .map(|i| {
            // Short fades so the speaker doesn't click on start/stop.
            let fade = (i.min(n - i) as f32 / (rate as f32 * 0.05)).min(1.0);
            let t = i as f32 / rate as f32;
            (2.0 * std::f32::consts::PI * freq * t).sin() * 0.25 * fade
        })
        .collect()
}

#[test]
#[ignore]
fn plays_tone_through_configured_output_device() {
    let selection = DeviceSelection {
        input: None,
        output: Some("USB Audio".to_string()),
    };

    let queue = PlaybackQueue::start_with(&selection)
        .expect("failed to open the configured output device");
    println!("output device opened");

    queue
        .enqueue(tone(0.6, 660.0, TTS_RATE), TTS_RATE)
        .expect("enqueue failed");
    queue
        .enqueue(tone(0.6, 880.0, TTS_RATE), TTS_RATE)
        .expect("enqueue failed");
    println!("queued 1.2s of audio at {TTS_RATE} Hz (device resamples as needed)");

    // `is_drained` previously tracked *seconds* computed at the caller's
    // original 44100Hz, decremented at the device's native rate (16000Hz
    // for the USB speaker) — a cross-rate float computation that always
    // left a tiny positive residual after `resample_linear`'s `floor()`
    // rounding, so this polling loop never terminated (it hung forever,
    // which is exactly what made the orchestrator stop responding after
    // the very first "Yes bos!"). This asserts it actually completes within
    // a bound generous enough for 1.2s of real audio plus scheduling slop.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !queue.is_drained() {
        assert!(
            std::time::Instant::now() < deadline,
            "is_drained() never returned true — playback tracking is stuck"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    println!("is_drained() confirmed true");

    // A little slack past drained for the hardware's own output latency.
    std::thread::sleep(Duration::from_millis(300));
    println!("playback finished without error");
}
