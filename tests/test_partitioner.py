from pathlib import Path
from elevenlabs_tts_mcp.partitioner import partition_text, strip_audio_tags


def test_strip_audio_tags_utility():
    raw_text = "Speaker 2: [matter-of-fact] Hoje vamos mergulhar na Aula 04 [excited] com MEDIDAS DE POSIÇÃO."
    cleaned = strip_audio_tags(raw_text)
    assert "[matter-of-fact]" not in cleaned
    assert "[excited]" not in cleaned
    assert "Speaker 2: Hoje vamos mergulhar na Aula 04 com MEDIDAS DE POSIÇÃO." in cleaned


def test_partition_text_with_strip_tags_enabled():
    text = "[excited] Olá pessoal! [whispers] Este é um teste secreto."
    chunks_with_tags = partition_text(text, max_chars=1300, strip_tags=False)
    assert "[excited]" in chunks_with_tags[0].text

    chunks_stripped = partition_text(text, max_chars=1300, strip_tags=True)
    assert "[excited]" not in chunks_stripped[0].text
    assert "[whispers]" not in chunks_stripped[0].text
    assert "Olá pessoal! Este é um teste secreto." in chunks_stripped[0].text


def test_partition_with_valid_delimiters():
    text = "Section 1 content.\n\n---\n\nSection 2 content."
    chunks = partition_text(text, max_chars=1300, respect_existing_delimiters=True)
    assert len(chunks) == 2
    assert chunks[0].text == "Section 1 content."
    assert chunks[1].text == "Section 2 content."


def test_partition_with_exceeded_delimiters():
    # If one section exceeds max_chars, '---' should be ignored
    long_section = "A" * 1400 + "."
    text = f"Section 1.\n\n---\n\n{long_section}"
    chunks = partition_text(text, max_chars=1300, respect_existing_delimiters=True)
    assert len(chunks) > 1
    # Check that no chunk exceeds max_chars
    for chunk in chunks:
        assert chunk.char_count <= 1300


def test_long_paragraph_sentence_splitting():
    # Long paragraph without \n\n, but with sentences
    sentences = [f"Esta é a frase número {i} do parágrafo." for i in range(50)]
    long_para = " ".join(sentences)
    chunks = partition_text(long_para, max_chars=500, respect_existing_delimiters=True)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.char_count <= 500


def test_sample_partitioning():
    sample_file = Path(__file__).parent.parent / "samples" / "short.tts"
    if sample_file.exists():
        text = sample_file.read_text(encoding="utf-8")
        chunks = partition_text(text, max_chars=1300, respect_existing_delimiters=True)
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.char_count <= 1300


def test_parse_speaker_segments():
    from elevenlabs_tts_mcp.partitioner import parse_speaker_segments

    voices = ["VOICE_CARLA", "VOICE_RAQUEL", "VOICE_NINA"]
    text = (
        "Speaker 2: [matter-of-fact] Olá a todos!\n"
        "Speaker 1: [excited] Que legal participar!\n"
        "Speaker 3: Vamos começar."
    )

    segments = parse_speaker_segments(text, voices)
    assert len(segments) == 3
    assert segments[0].voice_id == "VOICE_RAQUEL"  # Speaker 2 -> 2nd item (index 1)
    assert "[matter-of-fact] Olá a todos!" in segments[0].text
    assert "Speaker 2:" not in segments[0].text

    assert segments[1].voice_id == "VOICE_CARLA"   # Speaker 1 -> 1st item (index 0)
    assert "[excited] Que legal participar!" in segments[1].text
    assert "Speaker 1:" not in segments[1].text

    assert segments[2].voice_id == "VOICE_NINA"    # Speaker 3 -> 3rd item (index 2)
    assert "Vamos começar." in segments[2].text
    assert "Speaker 3:" not in segments[2].text

