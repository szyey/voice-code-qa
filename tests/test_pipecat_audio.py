"""Pipecat の音声パイプラインを起動し、挨拶・会話1往復と終了時の解放を確認する。"""
import asyncio
import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import bot


def test_pipecat_conversation(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pipecat")
    pytest.importorskip("openai")
    pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.workers import runner

    # 音声入出力と認識モデル、Windows 音声を置き換え、API にも接続しない。
    model = Mock(supported_languages=["ja"])
    consumed = Mock()

    def segments():
        consumed()
        yield from ()

    model.transcribe.return_value = (segments(), None)
    audio = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Mock(return_value=model)))
    monkeypatch.setitem(sys.modules, "pyaudio", SimpleNamespace(PyAudio=Mock(return_value=audio)))
    from pipecat.services.whisper import stt
    from pipecat.transports.local import audio as local

    monkeypatch.setattr(stt, "WhisperModel", sys.modules["faster_whisper"].WhisperModel)
    monkeypatch.setattr(local, "pyaudio", sys.modules["pyaudio"])
    monkeypatch.setattr(bot, "ROOT", tmp_path)
    monkeypatch.setattr(bot, "_add_cuda_dll_dirs", Mock())
    monkeypatch.setattr(bot, "WHISPER_DEVICE", "cpu")
    monkeypatch.setattr(bot, "LLM_PROVIDER", "opencode")
    monkeypatch.setenv("OPENCODE_API_KEY", "test-only")
    voice = Mock(voice_name="test", synth=AsyncMock(side_effect=[b"\x00\x10" * 3200, b"\x00\x60" * 3200]))
    monkeypatch.setattr(bot, "_Sapi", Mock(return_value=voice))

    async def exercise():
        llm = bot.make_llm()
        initial = llm.question
        recognizer = bot.make_stt(require_inference=True)
        monkeypatch.setattr(bot, "make_stt", lambda: recognizer)

        async def reply(context):
            assert llm.question is not initial
            assert "テストの質問" in str(context.messages[-1])
            await llm._push_llm_text("テストの回答です。")

        process = AsyncMock(side_effect=reply)
        monkeypatch.setattr(llm, "_process_context", process)
        monkeypatch.setattr(bot, "make_llm", lambda: llm)
        worker_runner = runner.WorkerRunner(handle_sigint=False)
        monkeypatch.setattr(runner, "WorkerRunner", lambda: worker_runner)
        loop = asyncio.get_running_loop()
        greeted = asyncio.Event()
        answered = asyncio.Event()

        def write(data):
            # 開始時の無音と、異なる振幅で合成した挨拶・返答を区別する。
            peak = np.max(np.frombuffer(data, dtype=np.int16), initial=0)
            if peak > 16000:
                loop.call_soon_threadsafe(answered.set)
            elif peak > 2000:
                loop.call_soon_threadsafe(greeted.set)

        mic = Mock()
        speaker = Mock(write=write)
        audio.open.side_effect = lambda **kw: mic if kw.get("input") else speaker
        task = asyncio.create_task(bot.run_bot())
        try:
            await asyncio.wait_for(greeted.wait(), timeout=15)
            await recognizer.push_frame(TranscriptionFrame(
                text="テストの質問です。", user_id="user", timestamp="2026-01-01T00:00:00Z"
            ))
            await asyncio.wait_for(answered.wait(), timeout=15)
        finally:
            try:
                await worker_runner.cancel()
                await asyncio.wait_for(task, timeout=10)
            finally:
                closed = llm._client.is_closed()
                if not closed:
                    await llm._client.close()
        assert closed
        process.assert_awaited_once()
        mic.close.assert_called_once()
        speaker.close.assert_called_once()
        audio.terminate.assert_called_once()

    errors = []
    sink = bot.logger.add(errors.append, level="ERROR")
    try:
        asyncio.run(exercise())
    finally:
        bot.logger.remove(sink)
    assert not errors
    model.transcribe.assert_called_once()
    samples = model.transcribe.call_args.args[0]
    assert samples.shape == (16000,) and samples.dtype == np.float32
    assert model.transcribe.call_args.kwargs["language"] == "ja"
    consumed.assert_called_once()
    assert "あなた: テストの質問" in capsys.readouterr().out
    assert voice.synth.await_count == 2
    assert "準備できました" in voice.synth.await_args_list[0].args[0]
    assert "テストの回答" in voice.synth.await_args_list[1].args[0]
    voice.close.assert_called_once()


@pytest.mark.skipif(
    sys.platform != "win32" or os.getenv("VOICE_QA_TEST_SAPI") != "1",
    reason="Windows で VOICE_QA_TEST_SAPI=1 を指定した場合のみ実行",
)
def test_windows_sapi_memory_stream():
    voice = bot._Sapi(bot.TTS_VOICE, bot.TTS_RATE)
    try:
        pcm = asyncio.run(voice.synth("音声の確認です。"))
        assert voice.voice_name and pcm and len(pcm) % 2 == 0 and any(pcm)
    finally:
        voice.close()


@pytest.mark.parametrize("phase", ["audio", "model", "pipeline"])
def test_startup_failure_closes_acquired_resources(tmp_path, monkeypatch, phase):
    pytest.importorskip("pipecat")
    pytest.importorskip("onnxruntime")
    audio = Mock()
    open_audio = Mock(return_value=audio)
    monkeypatch.setitem(sys.modules, "pyaudio", SimpleNamespace(PyAudio=open_audio))
    from pipecat.transports.local import audio as local

    monkeypatch.setattr(local, "pyaudio", sys.modules["pyaudio"])
    monkeypatch.setattr(bot, "ROOT", tmp_path)
    monkeypatch.setattr(bot, "make_stt", Mock())
    voice = Mock(voice_name="test")
    monkeypatch.setattr(bot, "_Sapi", Mock(return_value=voice))
    client = Mock(close=AsyncMock(), is_closed=Mock(return_value=False))
    model = Mock(return_value=SimpleNamespace(_client=client))
    monkeypatch.setattr(bot, "make_llm", model)
    failure = RuntimeError("test failure")
    if phase == "audio":
        open_audio.side_effect = failure
    elif phase == "model":
        model.side_effect = failure
    else:
        from pipecat.audio.vad import silero

        monkeypatch.setattr(silero, "SileroVADAnalyzer", Mock(side_effect=failure))
    with pytest.raises(RuntimeError, match="test failure"):
        asyncio.run(bot.run_bot())
    voice.close.assert_called_once()
    assert audio.terminate.call_count == int(phase != "audio")
    assert client.close.await_count == int(phase == "pipeline")


@pytest.mark.parametrize("pcm", [b"", bytes(1600), b"\x05"])
def test_invalid_audio_does_not_turn_into_silence(monkeypatch, pcm):
    pytest.importorskip("pipecat")
    from pipecat.frames.frames import ErrorFrame

    voice = Mock(voice_name="test", synth=AsyncMock(return_value=pcm))
    monkeypatch.setattr(bot, "_Sapi", Mock(return_value=voice))

    async def consume():
        tts = bot.make_tts()
        resample = AsyncMock(return_value=b"")
        tts._resampler = SimpleNamespace(resample=resample)
        try:
            frames = [frame async for frame in tts.run_tts("こんにちは", "example")]
            assert len(frames) == 1 and isinstance(frames[0], ErrorFrame)
            resample.assert_not_called()
        finally:
            await tts.cleanup()

    asyncio.run(consume())
    voice.close.assert_called_once()
