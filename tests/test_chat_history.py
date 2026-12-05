from pathlib import Path
from shutil import copy
from types import SimpleNamespace
from uuid import uuid4

import httpx
import streamlit as st
from streamlit.testing.v1 import AppTest


def test_chat_switch_refresh_and_clear(tmp_path, monkeypatch):
    app_dir = tmp_path / "rag"
    app_dir.mkdir()
    for filename in ("app.py", "chat_history.py"):
        copy(Path(__file__).resolve().parents[1] / "rag" / filename, app_dir)

    profile = SimpleNamespace(id=str(uuid4()))
    monkeypatch.setattr(st.components.v2, "component", lambda *a, **kw: lambda **kwargs: profile)
    docs = [{"doc_id": name, "source": f"{name}.pdf"} for name in ("policy", "outline")]
    request = httpx.Request("GET", "http://localhost")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=docs, request=request))

    def answer(url, json, timeout):
        source = {"id": 1, "source": json["document_id"] + ".pdf", "page": 2}
        return httpx.Response(200, json={"answer": "Fourteen days [1].", "sources": [source]}, request=request)

    monkeypatch.setattr(httpx, "post", answer)
    path = str(app_dir / "app.py")
    ui = AppTest.from_file(path).run()
    ui.chat_input[0].set_value("Loan period?").run()
    ui.button(key="chat_1").click().run()
    assert ui.expander[0].label == "View source citations"
    next(b for b in ui.button if b.label == "New chat").click().run()
    assert not ui.chat_message
    ui.selectbox[0].select("outline").run()
    ui.chat_input[0].set_value("When is the project due?").run()
    ui.button(key="chat_1").click().run()
    assert ui.selectbox[0].value == "policy"
    assert len(ui.chat_message) == 2

    second_tab = AppTest.from_file(path)
    second_tab.query_params["chat"] = "2"
    second_tab.run()
    assert second_tab.selectbox[0].value == "outline"
    assert len(second_tab.chat_message) == 2
    next(b for b in second_tab.button if b.label == "Clear Conversation").click().run()
    assert not second_tab.chat_message
    ui.run()
    assert len(ui.chat_message) == 2
    profile.id = str(uuid4())
    other_browser = AppTest.from_file(path).run()
    assert not other_browser.chat_message
    assert not other_browser.exception
