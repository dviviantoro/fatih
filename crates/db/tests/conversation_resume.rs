//! Integration tests for `Db::latest_active_conversation`, the query behind
//! `/config`'s "Resume previous conversation within (minutes)".
//!
//! These exercise the real schema through real migrations (SQLite is bundled,
//! so no server and no model files are involved) — unlike the pure-logic
//! `history_window` unit tests, this one needs an actual database.

use db::{Db, MessageRole};

/// A scratch database path that is removed when the test finishes.
struct TempDb(String);

impl TempDb {
    fn new() -> Self {
        let path = std::env::temp_dir()
            .join(format!("robot-db-test-{}.sqlite", uuid::Uuid::new_v4()))
            .to_string_lossy()
            .into_owned();
        Self(path)
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        // rusqlite may leave these alongside the database.
        let _ = std::fs::remove_file(format!("{}-wal", self.0));
        let _ = std::fs::remove_file(format!("{}-shm", self.0));
    }
}

async fn seed(db: &Db, channel: &str, text: &str) -> String {
    let id = db.create_conversation(channel).await.expect("create");
    db.create_message(&id, MessageRole::User, text.to_string(), None, false)
        .await
        .expect("message");
    id
}

#[tokio::test]
async fn resumes_the_most_recent_conversation_on_the_channel() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");

    let _older = seed(&db, "voice", "first").await;
    let newer = seed(&db, "voice", "second").await;

    let found = db
        .latest_active_conversation("voice", 30)
        .await
        .expect("query");
    assert_eq!(found.as_deref(), Some(newer.as_str()));
}

#[tokio::test]
async fn zero_minutes_disables_resumption() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    seed(&db, "voice", "hello").await;

    assert_eq!(
        db.latest_active_conversation("voice", 0).await.expect("query"),
        None,
        "0 must mean 'always start fresh', not 'resume anything'"
    );
}

#[tokio::test]
async fn does_not_cross_channels() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    seed(&db, "text", "typed in the chat page").await;

    assert_eq!(
        db.latest_active_conversation("voice", 30).await.expect("query"),
        None,
        "a voice session must not resume a typed-chat conversation"
    );
}

#[tokio::test]
async fn skips_conversations_that_never_got_a_message() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");

    // An aborted session: row created, nothing ever said.
    let _empty = db.create_conversation("voice").await.expect("create");
    let with_message = seed(&db, "voice", "actually said something").await;

    let found = db
        .latest_active_conversation("voice", 30)
        .await
        .expect("query");
    assert_eq!(
        found.as_deref(),
        Some(with_message.as_str()),
        "an empty conversation is not a topic worth resuming"
    );
}

#[tokio::test]
async fn ignores_conversations_older_than_the_window() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    let id = seed(&db, "voice", "long ago").await;

    // Backdate the message two hours; the row itself is what the query
    // filters on (MAX(m.created_at)).
    let conn = rusqlite::Connection::open(&tmp.0).expect("reopen");
    conn.execute(
        "UPDATE messages SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ','now','-120 minutes')
         WHERE conversation_id = ?1",
        [&id],
    )
    .expect("backdate");
    drop(conn);

    assert_eq!(
        db.latest_active_conversation("voice", 30).await.expect("query"),
        None,
        "a conversation older than the window must not be resumed"
    );
    assert_eq!(
        db.latest_active_conversation("voice", 180)
            .await
            .expect("query")
            .as_deref(),
        Some(id.as_str()),
        "...but a wide enough window should still find it"
    );
}

#[tokio::test]
async fn no_conversations_at_all_is_not_an_error() {
    let tmp = TempDb::new();
    let db = Db::open(&tmp.0).expect("open");
    assert_eq!(
        db.latest_active_conversation("voice", 30).await.expect("query"),
        None
    );
}
