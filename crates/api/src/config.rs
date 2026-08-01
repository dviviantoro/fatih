use serde::Deserialize;

fn default_tls_port() -> u16 {
    8443
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerSettings {
    pub host: String,
    pub port: u16,
    /// HTTPS listens here with a self-signed cert (generated on first run
    /// and cached under `data/tls/`), alongside plain HTTP on `port`.
    /// Browsers only grant `getUserMedia` mic access on a secure context —
    /// `https://` or `http://localhost` — so LAN clients (the Jetson's own
    /// IP) need this to use the voice tab.
    #[serde(default = "default_tls_port")]
    pub tls_port: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatabaseSettings {
    pub path: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelSettings {
    pub llm_gguf_path: String,
    pub whisper_model_path: String,
    pub whisper_server_bin: String,
    pub whisper_server_port: u16,
    pub wakeword_model_dir: String,
    pub wakeword_classifier_filename: String,
    pub tts_model_dir: String,
    pub embedding_model_path: String,
    pub embedding_tokenizer_path: String,
}

/// Which physical audio devices the hands-free loop should open, matched by
/// case-insensitive substring of the device name. Empty means "system
/// default", which is often wrong: on the Jetson the ALSA default input is a
/// 2ch/48kHz device, while a plugged-in USB microphone enumerates
/// separately, so hands-free mode captures nothing useful until this points
/// at the real mic.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AudioSettings {
    #[serde(default)]
    pub input_device: String,
    #[serde(default)]
    pub output_device: String,
}

impl AudioSettings {
    pub fn selection(&self) -> audio::DeviceSelection {
        audio::DeviceSelection {
            input: Some(self.input_device.clone()),
            output: Some(self.output_device.clone()),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Settings {
    pub server: ServerSettings,
    pub database: DatabaseSettings,
    pub models: ModelSettings,
    /// Optional: omitting the whole `[audio]` section keeps system defaults.
    #[serde(default)]
    pub audio: AudioSettings,
}

impl Settings {
    pub fn load(path: &str, example_path: &str) -> Result<Self, ConfigError> {
        if !std::path::Path::new(path).exists() {
            std::fs::copy(example_path, path)?;
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&raw)?)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error: {0}")]
    Parse(#[from] toml::de::Error),
}
