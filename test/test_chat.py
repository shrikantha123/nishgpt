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

    def test_chat_validation_errors(self):
        app = FastAPI()
        app.include_router(chat_router_module.router, prefix="/api/v1")
        app.dependency_overrides[chat_router_module.get_orchestrator_from_request] = lambda: Mock()
        client = TestClient(app)

        assert client.post("/api/v1/chat", json={"message": "", "history": []}).status_code == 422
        assert client.post("/api/v1/chat", json={"message": "a" * 5000, "history": []}).status_code == 422
        assert client.post("/api/v1/chat", json={
            "message": "hi",
            "history": [{"role": "invalid_role", "content": "hello"}],
        }).status_code == 422


class TestRerankAndConcurrency:
    @pytest.mark.asyncio
    async def test_rerank_failure_falls_back_to_retrieved_docs(self, monkeypatch):
        from langchain_core.documents import Document
        from exception.retrival_exception import SearchError
        import service.orchestrator as orch

        docs = [Document(page_content="Nishmitha fact")]
        monkeypatch.setattr(orch, "retrieve", AsyncMock(return_value=docs))
        monkeypatch.setattr(orch, "rerank_documents", AsyncMock(side_effect=SearchError("RERANK_FAILED", "limit")))
        captured = {}

        async def fake_generate(**kwargs):
            captured.update(kwargs)
            return GenerationResult(content="fallback ok")

        monkeypatch.setattr(orch, "generate_response", fake_generate)

        o = Orchestrator(vectorstore=Mock(), llm=Mock(), reranker=Mock())
        result = await o.run_chatbot("q", use_reranking=True)
        assert result["response"] == "fallback ok"
        assert "Nishmitha fact" in captured["context"]

    @pytest.mark.asyncio
    async def test_rerank_semaphore_limits_concurrency(self):
        import asyncio
        from langchain_core.documents import Document
        from rag.retrieval.reranker import rerank_documents

        in_flight = 0
        max_seen = 0

        class SlowReranker:
            async def acompress_documents(self, query, documents):
                nonlocal in_flight, max_seen
                in_flight += 1
                max_seen = max(max_seen, in_flight)
                await asyncio.sleep(0.02)
                in_flight -= 1
                return documents

        reranker = SlowReranker()
        docs = [Document(page_content="doc")]
        await asyncio.gather(*[rerank_documents("q", docs, reranker) for _ in range(6)])
        assert max_seen <= 2

    @pytest.mark.asyncio
    async def test_concurrent_chat_histories_isolated(self, monkeypatch):
        import asyncio
        import service.orchestrator as orch

        monkeypatch.setattr(orch, "retrieve", AsyncMock(return_value=[]))

        async def echo_history_generate(**kwargs):
            first_msg = kwargs["history"][0].content if kwargs["history"] else ""
            return GenerationResult(content=first_msg)

        monkeypatch.setattr(orch, "generate_response", echo_history_generate)
        o = Orchestrator(vectorstore=Mock(), llm=Mock())

        results = await asyncio.gather(*[
            o.run_chatbot("q", history=[{"role": "user", "content": f"secret_{i}"}], use_reranking=False)
            for i in range(10)
        ])
        for i, res in enumerate(results):
            assert res["response"] == f"secret_{i}"


from settings import settings


@pytest.mark.skipif(not settings.groq_api_key, reason="needs GROQ_API_KEY")
def test_live_groq_model_is_available():
    import httpx

    r = httpx.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        timeout=15,
    )
    assert r.status_code == 200
    available = {m["id"] for m in r.json().get("data", [])}
    assert settings.llm_model in available
