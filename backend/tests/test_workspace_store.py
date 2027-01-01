from app.workspace.store import WorkspaceStore


def test_workspace_isolation_and_recovery(tmp_path):
    path = tmp_path / "workspace.sqlite3"
    initial = WorkspaceStore(path)
    initial.migrate()
    with initial.connect() as db:
        db.executemany(
            "INSERT INTO users VALUES (?, ?, ?)",
            [("alice", "alice", "fixture"), ("bob", "bob", "fixture")],
        )
    alice_id, _ = initial.reserve("alice", "same-pdf")
    bob_id, _ = initial.reserve("bob", "same-pdf")
    assert alice_id != bob_id
    assert initial.catalog("alice") == []
    initial.fail(alice_id)

    reopened = WorkspaceStore(path)
    reopened.migrate()
    assert reopened.reserve("alice", "same-pdf") == (alice_id, None)
    reopened.finish(alice_id, {"document_id": alice_id}, "1706.03762")
    assert reopened.reserve("alice", "same-pdf") == (
        alice_id,
        {"document_id": alice_id},
    )
    assert reopened.catalog("alice") == [
        {"document_id": alice_id, "arxivId": "1706.03762"}
    ]
    assert reopened.document_ids("bob") == set()
    reopened.save_exchange("alice", {"id": "first", "answer": "private"})
    assert WorkspaceStore(path).exchanges("alice") == [
        {"id": "first", "answer": "private"}
    ]
    assert reopened.exchanges("bob") == []
