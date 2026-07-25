import asyncio
import logging
import os
import random
import re
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import httpx
from aiolimiter import AsyncLimiter
from elevenlabs_tts_mcp.config import AppConfig

# Load environment variables from .env if present
load_dotenv()

logger = logging.getLogger("elevenlabs_tts_mcp")

# Built-in fallback map for standard ElevenLabs voices
KNOWN_VOICE_MAP: Dict[str, str] = {
    "rachel": "21m00Tcm4TlvDq8ikWAM",
    "domi": "AZnzlk1XvdvUeBnXmlld",
    "bella": "EXAVITQu4vr4xnSDxMaL",
    "antoni": "ErXwobaYiN019PkySvjV",
    "elli": "MF3mGyEYCl7XYWbV9V6O",
    "josh": "TxGEqnHWrfWFTfGW9XjX",
    "arnold": "VR6AewLTigWG4xTspXxG",
    "adam": "pNInz6obpgDQGcFmaJgB",
    "sam": "yoZ06aGfMBs9XhSZ10t8"
}


class ElevenLabsTTSClient:
    def __init__(self, config: AppConfig):
        self.config = config
        self.api_key = os.environ.get("ELEVENLABS_API_KEY")
        
        rate_cfg = config.rate_limit
        self.limiter = AsyncLimiter(rate_cfg.max_requests_per_minute, 60)
        self.semaphore = asyncio.Semaphore(rate_cfg.max_concurrent_requests)
        self._voice_cache: Dict[str, str] = dict(KNOWN_VOICE_MAP)

    def _get_api_key(self) -> str:
        key = self.api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not key:
            err = "API key not found! Please set the ELEVENLABS_API_KEY environment variable or place it in .env."
            logger.error(f"[AUTH ERROR] {err}")
            raise RuntimeError(err)
        return key

    async def get_user_subscription(self) -> Dict[str, Any]:
        """Fetches user subscription details, converting character quota into credits.

        Returns:
            Dict containing tier, status, credits_used, credits_limit, credits_remaining,
            reset timestamp, and explanatory notes regarding model consumption rates.
        """
        api_key = self._get_api_key()
        headers = {"xi-api-key": api_key}
        url = "https://api.elevenlabs.io/v1/user/subscription"

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            response = await http_client.get(url, headers=headers)
            if response.status_code == 200:
                data = response.json()
                credits_used = data.get("character_count", 0)
                credits_limit = data.get("character_limit", 0)
                credits_remaining = max(0, credits_limit - credits_used)
                return {
                    "tier": data.get("tier"),
                    "status": data.get("status"),
                    "credits_used": credits_used,
                    "credits_limit": credits_limit,
                    "credits_remaining": credits_remaining,
                    "can_extend_credits_limit": data.get("can_extend_character_limit"),
                    "next_credits_reset_unix": data.get("next_character_count_reset_unix"),
                    "note": (
                        "ElevenLabs API reports quotas in character units, but actual credit consumption "
                        "per request depends on the model multiplier (e.g. 0.5x, 1x, or higher per input char)."
                    ),
                    "raw_response": data
                }
            else:
                err_msg = response.text
                logger.error(f"[API ERROR] Subscription fetch failed (HTTP {response.status_code}): {err_msg}")
                raise RuntimeError(f"ElevenLabs API error (HTTP {response.status_code}): {err_msg}")

    async def _resolve_voice_id(self, voice_name_or_id: str, client: httpx.AsyncClient) -> str:
        """Resolves a voice name or voice ID to a valid ElevenLabs voice_id string."""
        clean_name = voice_name_or_id.strip()
        
        # If it matches voice ID format (20+ chars alphanumeric)
        if len(clean_name) >= 18 and re.match(r'^[A-Za-z0-9_-]+$', clean_name):
            return clean_name

        lower_name = clean_name.lower()
        if lower_name in self._voice_cache:
            return self._voice_cache[lower_name]

        # Query API for voices list if available
        try:
            headers = {"xi-api-key": self._get_api_key()}
            resp = await client.get("https://api.elevenlabs.io/v1/voices", headers=headers, timeout=10.0)
            if resp.status_code == 200:
                data = resp.json()
                for voice in data.get("voices", []):
                    v_name = voice.get("name", "").lower()
                    v_id = voice.get("voice_id", "")
                    if v_id and v_name:
                        self._voice_cache[v_name] = v_id
                if lower_name in self._voice_cache:
                    return self._voice_cache[lower_name]
        except Exception as e:
            logger.warning(f"Failed to fetch voices list from ElevenLabs API: {e}")

        # Default fallback to Rachel if unresolvable
        return KNOWN_VOICE_MAP.get("rachel", "21m00Tcm4TlvDq8ikWAM")

    async def generate_speech_pcm(
        self,
        text_chunk: str,
        voice_id: Optional[str] = None,
        voice_name: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> bytes:
        """Generates raw 24kHz PCM audio bytes for a text chunk using ElevenLabs API (output_format=pcm_24000)."""
        api_key = self._get_api_key()
        model_name = self.config.generator.model
        selected_voice = voice_id or voice_name or self.config.get_default_voice_id()

        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json"
        }

        retry_attempts = self.config.rate_limit.retry_attempts
        backoff_factor = self.config.rate_limit.backoff_factor

        v_settings = self.config.voice_settings
        voice_settings_payload = {
            "stability": v_settings.stability,
            "similarity_boost": v_settings.similarity_boost,
            "style": v_settings.style,
            "use_speaker_boost": v_settings.use_speaker_boost,
            "speed": v_settings.speed
        }

        async with httpx.AsyncClient(timeout=60.0) as http_client:
            voice_id = await self._resolve_voice_id(selected_voice, http_client)
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_24000"

            payload = {
                "text": text_chunk,
                "model_id": model_name,
                "voice_settings": voice_settings_payload
            }

            for attempt in range(1, retry_attempts + 1):
                try:
                    async with self.limiter:
                        async with self.semaphore:
                            response = await http_client.post(url, headers=headers, json=payload)

                    if response.status_code == 200:
                        pcm_bytes = response.content
                        if pcm_bytes:
                            return pcm_bytes
                        raise RuntimeError("API responded with 200 OK but audio payload was empty.")

                    err_msg = response.text
                    is_rate_limit = response.status_code in (429, 503) or "quota" in err_msg.lower() or "rate" in err_msg.lower()

                    if is_rate_limit and attempt < retry_attempts:
                        sleep_time = max(20.0, (backoff_factor ** attempt) * 10.0 + random.uniform(0.5, 1.5))
                        logger.warning(
                            f"[RATE LIMIT {response.status_code}] API quota/rate limit hit. Backing off for {sleep_time:.1f}s before retry (Attempt {attempt}/{retry_attempts})..."
                        )
                        await asyncio.sleep(sleep_time)
                    else:
                        logger.error(f"[API ERROR] Request failed with status {response.status_code}: {err_msg}")
                        raise RuntimeError(f"ElevenLabs API error (HTTP {response.status_code}): {err_msg}")

                except Exception as e:
                    if attempt >= retry_attempts:
                        logger.error(f"[API ERROR] Request denied or failed on attempt {attempt}/{retry_attempts}: {e}")
                        raise RuntimeError(f"Failed to generate speech with ElevenLabs API (Attempt {attempt}/{retry_attempts}): {e}")
                    await asyncio.sleep((backoff_factor ** attempt) + random.uniform(0.5, 1.5))

        raise RuntimeError("Attempts exhausted while calling ElevenLabs API.")
