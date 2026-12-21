import json
import os
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.generation.generator import GenerationResult, generate_response
from rag.generation.prompt import get_rag_prompt
from router import chat as chat_router_module
from service.orchestrator import Orchestrator, _extract_media


class FakeLLM:
    """Returns the queued responses in order and records the messages it saw."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return self.responses.pop(0)


@tool
async def fake_images(number_of_images: int) -> str:
    """Show images."""
    return json.dumps({"images": ["/static/images/a.jpg"] * number_of_images})


class TestGenerator:
    @pytest.mark.asyncio
    async def test_plain_answer(self):
        llm = FakeLLM([AIMessage(content="hello")])
        result = await generate_response(get_rag_prompt(), llm, "hi", "ctx", [])
        assert result.content == "hello"
        assert result.tool_outputs == []

    @pytest.mark.asyncio
    async def test_tool_loop_keeps_prompt_and_returns_tool_output(self):
        call = {"name": "fake_images", "args": {"number_of_images": 2}, "id": "c1", "type": "tool_call"}
        llm = FakeLLM([AIMessage(content="", tool_calls=[call]), AIMessage(content="here you go")])

        result = await generate_response(
            get_rag_prompt(), llm, "show pics", "ctx", [HumanMessage(content="earlier")],
            tools=[fake_images],
        )

        assert result.content == "here you go"
        assert len(result.tool_outputs) == 1
        # second LLM call must still contain the original question + history + a ToolMessage
        second = llm.calls[1]
        assert any(isinstance(m, ToolMessage) for m in second)
        assert any(getattr(m, "content", "") == "show pics" for m in second)
        assert any(getattr(m, "content", "") == "earlier" for m in second)

    @pytest.mark.asyncio
    async def test_unknown_tool_does_not_crash(self):
        call = {"name": "nope", "args": {}, "id": "c9", "type": "tool_call"}
        llm = FakeLLM([AIMessage(content="", tool_calls=[call]), AIMessage(content="sorry")])
        result = await generate_response(get_rag_prompt(), llm, "x", "ctx", [], tools=[fake_images])
        assert result.content == "sorry"

    def test_custom_system_prompt_with_braces(self):
        prompt = get_rag_prompt("Answer in JSON like {\"a\": 1}")
        messages = prompt.invoke({"query": "q", "context": "c", "history": []}).to_messages()
        assert "{\"a\": 1}" in messages[0].content


class TestOrchestrator:
    def test_extract_media(self):
        outputs = [
            json.dumps({"images": ["/static/images/a.jpg"]}),
            json.dumps({"audios": [{"audio_url": "/static/audio/s.mp3", "thumbnail_url": None}]}),
            "not json",
        ]
        images, audios = _extract_media(outputs)
        assert images == ["/static/images/a.jpg"]
        assert audios[0]["audio_url"] == "/static/audio/s.mp3"

    @pytest.mark.asyncio
    async def test_client_history_is_used(self, monkeypatch):
        import service.orchestrator as orch

        monkeypatch.setattr(orch, "retrieve", AsyncMock(return_value=[]))
        captured = {}

        async def fake_generate(**kwargs):
            captured.update(kwargs)
            return GenerationResult(content="ok")

        monkeypatch.setattr(orch, "generate_response", fake_generate)

        o = Orchestrator(vectorstore=Mock(), llm=Mock())
        result = await o.run_chatbot(
            "q", history=[{"role": "user", "content": "before"}], use_reranking=False
        )
        assert result["response"] == "ok"
        assert [m.content for m in captured["history"]] == ["before"]
        assert o.chat_db.get_history("default") == []  # nothing leaked into shared session


class TestChatRoute:
    def test_chat_returns_images_and_audios(self):
        fake = Mock()
        fake.run_chatbot = AsyncMock(return_value={
            "response": "done",
            "images": ["/static/images/a.jpg"],
            "audios": [{"audio_url": "/static/audio/s.mp3", "thumbnail_url": "/static/thumbnails/s.jpg"}],
        })

        app = FastAPI()
        app.include_router(chat_router_module.router, prefix="/api/v1")
        app.dependency_overrides[chat_router_module.get_orchestrator_from_request] = lambda: fake
        client = TestClient(app)

        r = client.post("/api/v1/chat", json={
            "message": "show me pics",
            "history": [{"role": "user", "content": "hi"}],
        })

        assert r.status_code == 200
        body = r.json()
        assert body["content"] == "done"
        assert body["images"] == ["/static/images/a.jpg"]
        assert body["audios"][0]["audio_url"] == "/static/audio/s.mp3"
        kwargs = fake.run_chatbot.call_args.kwargs
        assert kwargs["history"][0].content == "hi"
