use axum::extract::{Path, State};
use axum::Json;
use db::Message;

use crate::error::ApiError;
use crate::state::AppState;

#[utoipa::path(
    get,
    path = "/api/conversations/{id}/messages",
    tag = "conversations",
    params(("id" = String, Path, description = "Conversation id")),
    responses(
        (status = 200, description = "OK", body = [Message]),
        (status = 404, description = "Not found")
    )
)]
pub async fn list_messages(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Vec<Message>>, ApiError> {
    if !state.db.conversation_exists(&id).await? {
        return Err(ApiError::NotFound {
            message: format!("conversation {id} not found"),
            code: "CONVERSATION_NOT_FOUND",
        });
    }
    Ok(Json(state.db.list_conversation_messages(&id).await?))
}

#[utoipa::path(
    get,
    path = "/api/conversations/recent",
    tag = "conversations",
    responses(
        (status = 200, description = "OK", body = db::RecentConversation)
    )
)]
pub async fn get_recent(
    State(state): State<AppState>,
) -> Result<Json<Option<db::RecentConversation>>, ApiError> {
    Ok(Json(state.db.recent_conversation_summary(6).await?))
}
