from uuid import uuid4

from app.workspace.auth import User
from app.workspace.store import workspace_store


def save_answer(user: User, request, mode: str, answer):
    exchange_id = uuid4().hex
    saved_answer = answer.model_copy(update={"exchange_id": exchange_id})
    workspace_store().save_exchange(
        user.id,
        {
            "id": exchange_id,
            "input": {"query": request.query, "document_ids": request.document_ids},
            "mode": mode,
            "answer": saved_answer.model_dump(mode="json"),
        },
    )
    return saved_answer
