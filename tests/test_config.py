import json
import pytest
from elevenlabs_tts_mcp.config import load_config, AppConfig, GeneratorConfig
from elevenlabs_tts_mcp.server import (
    get_config_template,
    check_job_progress
)


def test_load_default_config():
    config = load_config("non_existent_config.yaml")
    assert config.generator.provider == "elevenlabs"
    assert config.generator.model == "eleven_v3"
    assert config.audio.sample_rate == 48000
    assert config.partitioning.max_chars_per_partition == 5000
    assert config.voice_settings.stability == 0.5
    assert config.voice_settings.style == 0.15


def test_load_existing_config():
    config = load_config("config.yaml")
    assert config.generator.model == "eleven_v3"
    assert config.audio.channels == 1
    assert config.audio.sample_rate == 24000
    assert config.voice_settings.similarity_boost == 0.75
    assert config.voice_settings.style == 0.25
    assert config.voice_settings.stability == 0.35
    assert isinstance(config.voices, list)
    assert config.get_default_voice_id() == "mPDAoQyGzxBSkE0OAOKw"


def test_model_max_chars_limit_resolution():
    cfg_v3 = AppConfig(generator=GeneratorConfig(model="eleven_v3"))
    assert cfg_v3.get_max_chars_for_model() == 5000

    cfg_v2 = AppConfig(generator=GeneratorConfig(model="eleven_multilingual_v2"))
    assert cfg_v2.get_max_chars_for_model() == 5000

    cfg_turbo = AppConfig(generator=GeneratorConfig(model="eleven_turbo_v2_5"))
    assert cfg_turbo.get_max_chars_for_model() == 5000


def test_mcp_config_template_resource():
    template_yaml = get_config_template()
    assert "generator:" in template_yaml
    assert 'model: "eleven_v3"' in template_yaml
    assert "voice_settings:" in template_yaml
    assert "max_chars_per_partition: 5000" in template_yaml
    assert "eleven_multilingual_v2" in template_yaml


@pytest.mark.asyncio
async def test_check_job_progress_no_job():
    res = await check_job_progress("non_existent_output_folder_xyz")
    parsed = json.loads(res)
    assert parsed["status"] == "NO_JOB_FOUND"
