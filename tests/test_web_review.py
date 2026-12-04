"""Regression tests for deletion and historical retrieval context."""
from pathlib import Path
from tempfile import TemporaryDirectory

from retrieval.store import RetrievalStore, StoreError
from tests.retrieval_fixture import build_fixture, make_config


def test_delete_during_answer_keeps_database_until_request_finishes():
    with TemporaryDirectory() as path:
        root = Path(path)
        store = RetrievalStore(make_config(root, build_fixture(root, [])))
        conversation_id = store.create_conversation("临时会话")["conversation_id"]
        request = store.create_request(conversation_id, "查看", client_request_id="check",
                                       timezone="Asia/Shanghai")
        request_id = request["request_id"]
        store.update_request(request_id, status="running")
        try:
            store.delete_conversation(conversation_id)
        except StoreError as error:
            assert error.code == "conversation_busy"
        else:
            raise AssertionError("An in-flight reply must not be removed from under its writer")
        assert store.get_conversation(conversation_id)
        store.update_request(request_id, status="canceled")
        assert store.delete_conversation(conversation_id)["deleted"]
        assert store.get_request(request_id) is None
