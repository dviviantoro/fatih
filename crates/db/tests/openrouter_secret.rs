//! The OpenRouter API key is the only true secret this project stores, so its
//! handling gets its own tests: it must never be serialized back out, an
//! empty submission must not wipe it, and clearing must be explicit.

use db::{AppConfigUpdate, Db};

struct TempDb(String);
impl TempDb {
    fn new() -> Self {
        Self(
            std::env::temp_dir()
                .join(format!("robot-or-test-{}.sqlite", uuid::Uuid::new_v4()))
                .to_string_lossy()
                .into_owned(),
        )
    }
}
impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(format!("{}-wal", self.0));
        let _ = std::fs::remove_file(format!("{}-shm", self.0));
    }
}

async fn set_key(db: &Db, key: &str) {
    db.update_config(AppConfigUpdate {
        openrouter_api_key: Some(key.to_string()),
        ..Default::default()
    })
    .await
    .expect("update");
}

#[tokio::test]
async fn key_is_never_serialized_but_is_readable_internally() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    set_key(&db, "sk-or-v1-secretvalue8f2a").await;

    let cfg = db.get_config().await.expect("get");
    // Internal Rust access still sees it — that's how requests are signed.
    assert_eq!(cfg.openrouter_api_key, "sk-or-v1-secretvalue8f2a");

    // ...but the JSON the API hands to browsers must not contain it.
    let json = serde_json::to_string(&cfg).expect("serialize");
    assert!(
        !json.contains("secretvalue"),
        "API key leaked into serialized config: {json}"
    );
    assert!(json.contains("openrouter_api_key_set"));
}

#[tokio::test]
async fn hint_shows_only_the_last_four_characters() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    set_key(&db, "sk-or-v1-secretvalue8f2a").await;

    let cfg = db.get_config().await.expect("get");
    assert!(cfg.openrouter_api_key_set);
    assert_eq!(cfg.openrouter_api_key_hint, "…8f2a");
}

#[tokio::test]
async fn empty_submission_leaves_the_stored_key_alone() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    set_key(&db, "sk-or-original-key-1234").await;

    // Saving the config form without retyping the secret must not wipe it.
    set_key(&db, "").await;
    let cfg = db.get_config().await.expect("get");
    assert_eq!(cfg.openrouter_api_key, "sk-or-original-key-1234");
    assert!(cfg.openrouter_api_key_set);
}

#[tokio::test]
async fn clearing_is_explicit_and_actually_removes_the_key() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    set_key(&db, "sk-or-original-key-1234").await;

    db.update_config(AppConfigUpdate {
        clear_openrouter_api_key: Some(true),
        ..Default::default()
    })
    .await
    .expect("clear");

    let cfg = db.get_config().await.expect("get");
    assert_eq!(cfg.openrouter_api_key, "");
    assert!(!cfg.openrouter_api_key_set);
    assert_eq!(cfg.openrouter_api_key_hint, "");
}

#[tokio::test]
async fn clear_wins_over_a_simultaneously_submitted_key() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    set_key(&db, "sk-or-original-key-1234").await;

    db.update_config(AppConfigUpdate {
        openrouter_api_key: Some("sk-or-stale-form-value".to_string()),
        clear_openrouter_api_key: Some(true),
        ..Default::default()
    })
    .await
    .expect("update");

    assert_eq!(db.get_config().await.expect("get").openrouter_api_key, "");
}

#[tokio::test]
async fn backend_defaults_to_local() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    assert_eq!(db.get_config().await.expect("get").llm_backend, "local");
}
