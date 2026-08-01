//! Lists the audio devices cpal can see, and which ones it would pick by
//! default. `#[ignore]`d because it depends on the machine's actual sound
//! hardware, per this repo's convention for tests needing real devices.
//!
//! Run with:
//! `cargo test -p audio --test device_probe -- --ignored --nocapture`

use cpal::traits::{DeviceTrait, HostTrait};

#[test]
#[ignore]
fn list_audio_devices() {
    let host = cpal::default_host();

    println!("\n================ INPUT DEVICES ================");
    match host.input_devices() {
        Ok(devices) => {
            for (i, d) in devices.enumerate() {
                let name = d.to_string();
                print!("[{i}] {name}");
                match d.default_input_config() {
                    Ok(c) => println!(
                        "  -> default cfg: {} ch @ {} Hz, {:?}",
                        c.channels(),
                        c.sample_rate(),
                        c.sample_format()
                    ),
                    Err(e) => println!("  -> no default input config: {e}"),
                }
            }
        }
        Err(e) => println!("input_devices() failed: {e}"),
    }

    println!("\n================ OUTPUT DEVICES ================");
    match host.output_devices() {
        Ok(devices) => {
            for (i, d) in devices.enumerate() {
                let name = d.to_string();
                print!("[{i}] {name}");
                match d.default_output_config() {
                    Ok(c) => println!(
                        "  -> default cfg: {} ch @ {} Hz, {:?}",
                        c.channels(),
                        c.sample_rate(),
                        c.sample_format()
                    ),
                    Err(e) => println!("  -> no default output config: {e}"),
                }
            }
        }
        Err(e) => println!("output_devices() failed: {e}"),
    }

    println!("\n================ WHAT THE APP WOULD PICK ================");
    match host.default_input_device() {
        Some(d) => println!(
            "default INPUT : {}  (cfg: {:?})",
            d.to_string(),
            d.default_input_config()
                .map(|c| format!("{} ch @ {} Hz", c.channels(), c.sample_rate()))
                .unwrap_or_else(|e| format!("ERROR: {e}"))
        ),
        None => println!("default INPUT : <none> -- MicStream::start would fail"),
    }
    match host.default_output_device() {
        Some(d) => println!(
            "default OUTPUT: {}  (cfg: {:?})",
            d.to_string(),
            d.default_output_config()
                .map(|c| format!("{} ch @ {} Hz", c.channels(), c.sample_rate()))
                .unwrap_or_else(|e| format!("ERROR: {e}"))
        ),
        None => println!("default OUTPUT: <none> -- PlaybackQueue::start would fail"),
    }
    println!();
}
