import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Any
import yaml

# Per-model single-request character limits enforced by ElevenLabs API
MODEL_CHAR_LIMITS: Dict[str, int] = {
    "eleven_v3": 5000,
    "eleven_multilingual_v2": 10000,
    "eleven_turbo_v2_5": 40000,
    "eleven_flash_v2_5": 40000,
    "eleven_turbo_v2": 30000,
    "eleven_flash_v2": 30000,
    "eleven_monolingual_v1": 10000,
}

# Per-model Audio Tags support flag
MODEL_SUPPORTS_AUDIO_TAGS: Dict[str, bool] = {
    "eleven_v3": True,
    "eleven_multilingual_v2": False,
    "eleven_turbo_v2_5": False,
    "eleven_flash_v2_5": False,
    "eleven_turbo_v2": False,
    "eleven_flash_v2": False,
    "eleven_monolingual_v1": False,
}


@dataclass
class GeneratorConfig:
    provider: str = "elevenlabs"
    model: str = "eleven_v3"


@dataclass
class RateLimitConfig:
    max_requests_per_minute: int = 20
    max_concurrent_requests: int = 3
    retry_attempts: int = 3
    backoff_factor: float = 2.0


@dataclass
class PartitioningConfig:
    max_chars_per_partition: int = 5000
    respect_existing_delimiters: bool = True
    strip_unsupported_tags: bool = True


@dataclass
class VoiceSettingsConfig:
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.15
    use_speaker_boost: bool = True
    speed: float = 1.0


@dataclass
class VoiceSpec:
    voice_id: str = "21m00Tcm4TlvDq8ikWAM"


@dataclass
class AudioConfig:
    format: str = "wav"
    sample_rate: int = 48000
    sample_width_bytes: int = 2
    channels: int = 1
    output_dir: str = "output"
    inter_partition_pause_ms: int = 300
    naming_pattern: str = "{input_name}_part{part_num:02d}.wav"
    combine_full: bool = True


@dataclass
class AppConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    partitioning: PartitioningConfig = field(default_factory=PartitioningConfig)
    voice_settings: VoiceSettingsConfig = field(default_factory=VoiceSettingsConfig)
    voices: Any = field(default_factory=lambda: [
        "21m00Tcm4TlvDq8ikWAM"
    ])
    audio: AudioConfig = field(default_factory=AudioConfig)

    def get_default_voice_id(self) -> str:
        """Returns the configured default Voice ID (the first item if a list, or default_voice_id if dict)."""
        if isinstance(self.voices, list) and self.voices:
            return str(self.voices[0])
        if isinstance(self.voices, dict):
            return str(
                self.voices.get("default_voice_id") or
                self.voices.get("default_voice") or
                "21m00Tcm4TlvDq8ikWAM"
            )
        return "21m00Tcm4TlvDq8ikWAM"

    def get_max_chars_for_model(self) -> int:
        """Returns the effective maximum characters per request based on the configured model."""
        model_limit = MODEL_CHAR_LIMITS.get(self.generator.model, 5000)
        return min(self.partitioning.max_chars_per_partition, model_limit)

    def model_supports_audio_tags(self) -> bool:
        """Returns True if the currently configured model supports Audio Tags ([whispers], [excited], etc.)."""
        return MODEL_SUPPORTS_AUDIO_TAGS.get(self.generator.model, False)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Loads application configuration.

    Resolution Order:
    1. If `config_path` is explicitly specified, load that file.
    2. If omitted, search for 'config.yaml' in current directory or project root.
    3. If no file is found, fallback to built-in default AppConfig dataclass.
    """
    if config_path:
        target_path = Path(config_path)
    else:
        cwd_config = Path("config.yaml")
        pkg_root_config = Path(__file__).parent.parent.parent / "config.yaml"
        if cwd_config.is_file():
            target_path = cwd_config
        elif pkg_root_config.is_file():
            target_path = pkg_root_config
        else:
            target_path = cwd_config

    if not target_path.is_file():
        return AppConfig()

    with open(target_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    gen_data = data.get("generator", {})
    rate_data = data.get("rate_limit", {})
    part_data = data.get("partitioning", {})
    voice_settings_data = data.get("voice_settings", {})
    voices_data = data.get("voices", {})
    audio_data = data.get("audio", {})

    generator = GeneratorConfig(
        provider=gen_data.get("provider", "elevenlabs"),
        model=gen_data.get("model", "eleven_v3")
    )
    rate_limit = RateLimitConfig(
        max_requests_per_minute=rate_data.get("max_requests_per_minute", 20),
        max_concurrent_requests=rate_data.get("max_concurrent_requests", 3),
        retry_attempts=rate_data.get("retry_attempts", 3),
        backoff_factor=float(rate_data.get("backoff_factor", 2.0))
    )
    
    default_max_chars = MODEL_CHAR_LIMITS.get(generator.model, 5000)
    configured_max_chars = part_data.get("max_chars_per_partition", default_max_chars)

    partitioning = PartitioningConfig(
        max_chars_per_partition=int(configured_max_chars),
        respect_existing_delimiters=bool(part_data.get("respect_existing_delimiters", True)),
        strip_unsupported_tags=bool(part_data.get("strip_unsupported_tags", True))
    )

    voice_settings = VoiceSettingsConfig(
        stability=float(voice_settings_data.get("stability", 0.5)),
        similarity_boost=float(voice_settings_data.get("similarity_boost", 0.75)),
        style=float(voice_settings_data.get("style", 0.15)),
        use_speaker_boost=bool(voice_settings_data.get("use_speaker_boost", True)),
        speed=float(voice_settings_data.get("speed", 1.0))
    )

    audio = AudioConfig(
        format=audio_data.get("format", "wav"),
        sample_rate=int(audio_data.get("sample_rate", 48000)),
        sample_width_bytes=int(audio_data.get("sample_width_bytes", 2)),
        channels=int(audio_data.get("channels", 1)),
        output_dir=audio_data.get("output_dir", "output"),
        inter_partition_pause_ms=int(audio_data.get("inter_partition_pause_ms", 300)),
        naming_pattern=audio_data.get("naming_pattern", "{input_name}_part{part_num:02d}.wav"),
        combine_full=bool(audio_data.get("combine_full", True))
    )

    return AppConfig(
        generator=generator,
        rate_limit=rate_limit,
        partitioning=partitioning,
        voice_settings=voice_settings,
        voices=voices_data if isinstance(voices_data, (dict, list)) else [],
        audio=audio
    )
