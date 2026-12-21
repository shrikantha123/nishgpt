import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from service.image_service import get_images, list_images
from tools.image_tool import show_images


class TestImageService:
    """Tests for image selection service."""

    def test_list_images_returns_files(self):
        images = list_images()
        assert len(images) > 0
        assert all(p.is_file() for p in images)

    def test_get_images_returns_urls(self):
        urls = get_images(3)
        assert len(urls) == 3
        assert all(u.startswith("/static/") for u in urls)

    def test_get_images_clamps_to_available(self):
        urls = get_images(1000)
        assert len(urls) == len(list_images())

    def test_get_images_zero_or_negative(self):
        assert get_images(0) == []
        assert get_images(-5) == []


class TestImageTool:
    """Tests for the show_images LangChain tool."""

    @pytest.mark.asyncio
    async def test_show_images_returns_json_payload(self):
        result = await show_images.ainvoke({"number_of_images": 2})
        payload = json.loads(result)
        assert payload["shown"] is True
        assert payload["count"] == 2
        assert len(payload["images"]) == 2
        assert all(u.startswith("/static/") for u in payload["images"])

    @pytest.mark.asyncio
    async def test_show_images_clamps_count(self):
        result = await show_images.ainvoke({"number_of_images": 999})
        payload = json.loads(result)
        assert payload["count"] == len(list_images())

    @pytest.mark.asyncio
    async def test_show_images_tool_metadata(self):
        assert show_images.name == "show_images"
        assert "number_of_images" in show_images.args

    @pytest.mark.asyncio
    async def test_show_images_defaults_when_omitted_or_none(self):
        for args in ({}, {"number_of_images": None}):
            result = await show_images.ainvoke(args)
            payload = json.loads(result)
            assert payload["shown"] is True
            assert payload["count"] == 3
            assert len(payload["images"]) == 3
