use axum_server::tls_rustls::RustlsConfig;

const CERT_PATH: &str = "data/tls/cert.pem";
const KEY_PATH: &str = "data/tls/key.pem";

/// Loads the cached self-signed TLS cert/key from `data/tls/`, generating a
/// fresh one (valid for `localhost`, `127.0.0.1`, and every local network
/// interface's IP) on first run. Browsers only grant `getUserMedia` mic
/// access on a secure context — `https://` or `http://localhost` — so
/// clients opening the Jetson's LAN IP need HTTPS to use the voice tab.
pub async fn load_or_generate() -> std::io::Result<RustlsConfig> {
    if !std::path::Path::new(CERT_PATH).exists() || !std::path::Path::new(KEY_PATH).exists() {
        generate_and_save()?;
    }
    RustlsConfig::from_pem_file(CERT_PATH, KEY_PATH).await
}

fn generate_and_save() -> std::io::Result<()> {
    let mut san: Vec<String> = vec!["localhost".to_string(), "127.0.0.1".to_string()];
    if let Ok(interfaces) = if_addrs::get_if_addrs() {
        for iface in interfaces {
            if !iface.is_loopback() {
                san.push(iface.ip().to_string());
            }
        }
    }

    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(san).map_err(std::io::Error::other)?;

    std::fs::create_dir_all("data/tls")?;
    std::fs::write(CERT_PATH, cert.pem())?;
    std::fs::write(KEY_PATH, signing_key.serialize_pem())?;
    tracing::info!(cert = CERT_PATH, key = KEY_PATH, "generated self-signed TLS certificate");
    Ok(())
}
