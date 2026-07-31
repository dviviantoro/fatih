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

#[derive(Debug, Clone, Deserialize)]
pub struct Settings {
    pub server: ServerSettings,
    pub database: DatabaseSettings,
    pub models: ModelSettings,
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
