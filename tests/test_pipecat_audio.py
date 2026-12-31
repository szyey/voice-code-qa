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
                await llm._client.close()
        process.assert_awaited_once()
        mic.close.assert_called_once()
        speaker.close.assert_called_once()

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
