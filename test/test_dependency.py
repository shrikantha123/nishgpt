import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dependency.injection_service import get_injetion
from fastapi import Request
from unittest.mock import Mock, AsyncMock


class TestInjectionService:
    """Tests for dependency injection service."""

    @pytest.mark.asyncio
    async def test_get_injetion_from_request_state(self):
        """Test getting injection instance from request state."""
        mock_injection = Mock()
        mock_request = Mock(spec=Request)
        mock_request.app.state.injetion = mock_injection

        result = await get_injetion(mock_request)

        assert result == mock_injection

    @pytest.mark.asyncio
    async def test_get_injetion_returns_none_when_not_set(self):
        """Test getting injection when not set in request state."""
        mock_request = Mock(spec=Request)
        mock_request.app.state = Mock()
        mock_request.app.state.injetion = None

        result = await get_injetion(mock_request)

        assert result is None

    @pytest.mark.asyncio
    async def test_get_injetion_with_custom_injection_instance(self):
        """Test getting custom injection instance."""
        custom_injection = Mock()
        custom_injection.name = "CustomInjection"
        mock_request = Mock(spec=Request)
        mock_request.app.state.injetion = custom_injection

        result = await get_injetion(mock_request)

        assert result == custom_injection
        assert result.name == "CustomInjection"
