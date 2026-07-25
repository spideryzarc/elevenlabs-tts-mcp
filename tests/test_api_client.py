import json
import pytest
import httpx
from unittest.mock import AsyncMock, patch, MagicMock

from elevenlabs_tts_mcp.config import load_config
from elevenlabs_tts_mcp.api_client import ElevenLabsTTSClient
from elevenlabs_tts_mcp.server import get_user_subscription


@pytest.mark.asyncio
async def test_get_user_subscription_success(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test_key_12345")
    config = load_config("non_existent_config.yaml")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "tier": "starter",
        "status": "active",
        "character_count": 12500,
        "character_limit": 30000,
        "can_extend_character_limit": True,
        "next_character_count_reset_unix": 1750000000
    }

    mock_get = AsyncMock(return_value=mock_response)

    with patch.object(httpx.AsyncClient, "get", mock_get):
        client = ElevenLabsTTSClient(config)
        res = await client.get_user_subscription()

        assert res["tier"] == "starter"
        assert res["status"] == "active"
        assert res["credits_used"] == 12500
        assert res["credits_limit"] == 30000
        assert res["credits_remaining"] == 17500
        assert res["can_extend_credits_limit"] is True
        assert res["next_credits_reset_unix"] == 1750000000
        assert "credit" in res["note"].lower()


@pytest.mark.asyncio
async def test_get_user_subscription_mcp_tool(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test_key_12345")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "tier": "pro",
        "status": "active",
        "character_count": 50000,
        "character_limit": 100000,
        "can_extend_character_limit": False,
        "next_character_count_reset_unix": 1750000000
    }

    mock_get = AsyncMock(return_value=mock_response)

    with patch.object(httpx.AsyncClient, "get", mock_get):
        tool_output_str = await get_user_subscription()
        data = json.loads(tool_output_str)

        assert data["tier"] == "pro"
        assert data["credits_used"] == 50000
        assert data["credits_limit"] == 100000
        assert data["credits_remaining"] == 50000


