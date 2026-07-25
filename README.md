# ElevenLabs TTS MCP Server (`elevenlabs-tts-mcp`)

A Python-based Model Context Protocol (MCP) server designed to automate Text-to-Speech (TTS) audio generation via the ElevenLabs API from `.tts` script files (such as `samples/short.tts`).

## Key Features & ElevenLabs Specifics

- **Model-Aware Smart Paragraph Partitioning**:
  - Automatically respects ElevenLabs per-request character limits by model:
    - **`eleven_v3`**: 5,000 characters per request.
    - **`eleven_multilingual_v2`**: 10,000 characters per request.
    - **`eleven_turbo_v2_5` / `eleven_flash_v2_5`**: 40,000 characters per request.
  - Splits text into continuous partitions respecting `---` section delimiters and sentence boundaries (`.`, `!`, `?`, `:`).
- **`eleven_v3` Audio Tags Support**:
  - Full support for expressive **Audio Tags** in square brackets `[ ]` directly within script inputs when using `eleven_v3`:
    - **Emotions**: `[excited]`, `[sad]`, `[angry]`, `[sarcastic]`, `[curious]`
    - **Delivery/Pacing**: `[whispers]`, `[shouts]`, `[quietly]`
    - **Non-verbal Reactions**: `[laughs]`, `[sighs]`, `[gasps]`, `[clears throat]`, `[exhales]`
- **Voice Settings Control**:
  - Fine-grained control over `stability`, `similarity_boost`, `style` exaggeration, `use_speaker_boost`, and `speed` (0.7x to 1.2x) via `config.yaml`.
- **Quota Protection & Rate Limiting**: Built using `aiolimiter` and `asyncio.Semaphore` to manage rate limits (20 RPM) and concurrency with exponential backoff retries.
- **Direct Video Editor Compatibility (48000 Hz, pcm_s16le, Mono)**: Requests raw 24kHz PCM from ElevenLabs (`output_format="pcm_24000"`) and resamples to 48,000 Hz `pcm_s16le` Mono (1 channel). Ensures 100% audio clock sync in video editing software (DaVinci Resolve, Premiere, CapCut, Kdenlive, Final Cut).
- **Real-Time Job Progress & File Logging**: Automatically writes `generation.log` and `progress.json` to the output directory during batch operations. Clients can track live progress via the `check_job_progress` tool.
- **Secure `config.yaml`**: API keys are loaded dynamically from environment variables (`ELEVENLABS_API_KEY` or `.env`).
- **Exposed Config & Knowledge Resources**: MCP clients can dynamically fetch `config://schema`, `config://template`, `elevenlabs://models`, and `elevenlabs://audio-tags`.

---

## Configuration (`config.yaml`)

```yaml
generator:
  provider: "elevenlabs"
  model: "eleven_v3" # Options: eleven_v3, eleven_multilingual_v2, eleven_turbo_v2_5, eleven_flash_v2_5

rate_limit:
  max_requests_per_minute: 20
  max_concurrent_requests: 3
  retry_attempts: 3
  backoff_factor: 2.0

partitioning:
  max_chars_per_partition: 5000
  respect_existing_delimiters: true

voice_settings:
  stability: 0.5
  similarity_boost: 0.75
  style: 0.15
  use_speaker_boost: true
  speed: 1.0

voices:
  default_voice: "Rachel"
  speakers:
    "Speaker 1":
      voice_name: "Rachel"
      prompt_prefix: ""
    "Speaker 2":
      voice_name: "Adam"
      prompt_prefix: ""

audio:
  format: "wav"
  sample_rate: 48000
  sample_width_bytes: 2
  channels: 1
  output_dir: "output"
  inter_partition_pause_ms: 300
  naming_pattern: "{input_name}_part{part_num:02d}.wav"
  combine_full: true
```

---

## MCP Resources & Tools

### Exposed MCP Resources

1. **`config://schema`**: Returns the complete JSON schema definition and field documentation for building custom `config.yaml` files.
2. **`config://template`**: Returns the actual content of `config.yaml` as a YAML string.
3. **`elevenlabs://models`**: Returns structured JSON with available models, character limits per request, language support, and feature recommendations.
4. **`elevenlabs://audio-tags`**: Returns a guide and reference list of Audio Tags supported by `eleven_v3` (`[whispers]`, `[excited]`, `[laughs]`, `[sighs]`, etc.).

### Exposed MCP Tools

1. **`generate_tts_from_file`**:
   - `file_path`: Path to the `.tts` script file.
   - `config_path`: (Optional) Path to a custom `config.yaml`.
   - `output_dir`: (Optional) Output directory path for `.wav` files.
   - `max_chars_per_partition`: (Optional) Custom character limit per partition (defaults to model's max limit).
   - `combine_parts`: If `True`, also generates `{input_name}_complete.wav`.

2. **`check_job_progress`**:
   - `output_dir`: (Optional) Target output directory path (defaults to `'output'`). Reads real-time `progress.json` and recent lines of `generation.log`.

3. **`partition_tts_file`**:
   - Inspection/dry-run tool. Displays the partition count, character breakdown, and preview without making API calls.

4. **`validate_config`**:
   - Validates `config.yaml` syntax, voice settings, effective character limits by model, and environment API key status.

---

## Installation & Usage

### 1. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install pytest pytest-asyncio  # Optional for testing
```

### 2. Running Automated Tests
```bash
.venv/bin/python -m pytest -v
```

### 3. Registering the MCP Server
In your MCP client settings (Gemini / Claude / VSCode MCP settings):

```json
{
  "mcpServers": {
    "elevenlabs-tts-mcp": {
      "command": "/home/einstein/projects/elevenlabs-tts-mcp/.venv/bin/python",
      "args": ["-m", "elevenlabs_tts_mcp.server"],
      "env": {
        "ELEVENLABS_API_KEY": "YOUR_KEY_HERE"
      }
    }
  }
}
```
