import asyncio
import re
import sys
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock

import pytest

import bot


@pytest.fixture
def code(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "ROOT", tmp_path)
    path = tmp_path / "demo.py"
    path.write_text("\n".join(map(str, range(1, 501))), encoding="utf-8")
    return path


def test_start_only_reaches_requested_line(code):
    callback = AsyncMock()
    llm = bot._QuestionLLM()
    llm.question.pending.add("read")
    params = Obj(result_callback=callback, llm=llm, tool_call_id="read")
    asyncio.run(bot.read_file(params, code.name, start=300))
    callback.assert_awaited_once()
    lines = callback.call_args.args[0].splitlines()
    assert lines[1:] == [f"{n}: {n}" for n in range(300, 450)]
    assert "(500-500行" in bot._read(code.name, 500)
    assert "500 行しか" in bot._read(code.name, 501)
    assert "(1-1行" in bot._read(code.name, -5, -1)
    assert "(2-4行" in bot._read(code.name, 4, 2)


def test_column_continuation_round_trip(code):
    text = "あいうえお" * 6000
    code.write_text(text, encoding="utf-8")
    parts = []
    column = 1
    for _ in range(5):
        result = bot._read(code.name, 1, column=column)
        assert len(result) <= bot.MAX_RESULT_CHARS
        parts.append(result.splitlines()[1].removeprefix("1: "))
        next_column = re.search(r"start=1, column=(\d+)", result)
        if not next_column:
            break
        column = int(next_column.group(1))
    assert "".join(parts) == text
    assert "開始列" in bot._read(code.name, 1, column=len(text) + 1)


def test_continuation_header_ends_at_last_shown_row(code):
    code.write_text("x" * 8000 + "\n" + "y" * 8000 + "\nlast", encoding="utf-8")
    result = bot._read(code.name, 1)
    assert "(1-2行" in result and "start=2, column=" in result
    column = int(result.split("column=")[1].split()[0])
    assert bot._read(code.name, 2, column=column).endswith("\n3: last")


class Stream:
    def __init__(self, events):
        self.events = events
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def __aiter__(self):
        for event in self.events:
            yield event


def client_for(provider, contents, present=True):
    model = bot._llm_model()
    pages = Stream([Obj(id=model)] if present else [])
    if provider == "claude":
        events = [Obj(type="message_start")]
        events.extend(Obj(type="content_block_delta", delta=Obj(text=s)) for s in contents)
        models = Obj(list=lambda: pages)
    else:
        events = [Obj(choices=[])]
        events.extend(Obj(choices=[Obj(delta=Obj(content=s))]) for s in contents)
        models = Obj(list=AsyncMock(return_value=pages))
    streams = [Stream(events) for _ in range(3)]
    endpoint = Obj(create=AsyncMock(side_effect=streams))
    return Obj(models=models, messages=endpoint, chat=Obj(completions=endpoint)), streams


@pytest.mark.parametrize("provider", ["claude", "opencode"])
@pytest.mark.parametrize("contents,success", [([], False), (["", " "], False), (["", "本文"], True)])
def test_nonempty_body_and_stream_cleanup(provider, contents, success, monkeypatch):
    monkeypatch.setattr(bot, "LLM_PROVIDER", provider)
    client, streams = client_for(provider, contents)
    assert asyncio.run(bot._check_llm(client)) is success
    assert [s.closed for s in streams] == [True, success, success]


@pytest.mark.parametrize("provider", ["claude", "opencode"])
def test_missing_model_skips_audio(provider, monkeypatch):
    monkeypatch.setattr(bot, "LLM_PROVIDER", provider)
    client, _ = client_for(provider, [], present=False)
    stt = Mock()
    monkeypatch.setattr(bot, "make_stt", stt)
    assert asyncio.run(bot.check(client)) is False
    stt.assert_not_called()


@pytest.mark.parametrize("pcm,success", [
    (b"\x00\x11", True), (b"", False), (b"\x01", False),
    (bytes(32000), False), (RuntimeError(), False),
])
def test_audio_check_closes_sapi(monkeypatch, pcm, success):
    monkeypatch.setattr(bot, "_check_llm", AsyncMock(return_value=True))
    monkeypatch.setattr(bot, "make_stt", Mock())
    voice = Obj(synth=AsyncMock(side_effect=[pcm]), voice_name="Japanese", close=Mock())
    monkeypatch.setattr(bot, "_Sapi", Mock(return_value=voice))
    assert asyncio.run(bot.check()) is success
    voice.close.assert_called_once()


@pytest.mark.parametrize("success,code", [(False, 1), (True, 0)])
def test_check_exit_status(monkeypatch, success, code):
    monkeypatch.setattr(sys, "argv", ["bot.py", "--check"])
    monkeypatch.setattr(bot, "LLM_PROVIDER", "opencode")
    monkeypatch.setenv("OPENCODE_API_KEY", "test-only")
    monkeypatch.setattr(bot, "logger", Mock())
    monkeypatch.setattr(bot, "check", AsyncMock(return_value=success))
    with pytest.raises(SystemExit) as exc:
        bot.main()
    assert exc.value.code == code


def test_timeout_stops_before_audio(monkeypatch):
    monkeypatch.setattr(bot, "_check_llm", AsyncMock(side_effect=asyncio.TimeoutError))
    stt = Mock()
    monkeypatch.setattr(bot, "make_stt", stt)
    assert asyncio.run(bot.check()) is False
    stt.assert_not_called()


@pytest.mark.parametrize("available", [False, True])
def test_cpu_fallback_must_run_inference(monkeypatch, available):
    devices = []

    def transcribe(*args, **kwargs):
        def segments():
            devices.append("cpu")
            if not available:
                raise RuntimeError("model failed during inference")
            yield "ok"

        return segments(), None

    def build(device, **kwargs):
        if device != "cpu":
            raise RuntimeError("no GPU")
        return Obj(_model=Obj(transcribe=transcribe))

    build.Settings = Obj
    monkeypatch.setattr(bot, "WHISPER_DEVICE", "cuda")
    monkeypatch.setattr(bot, "_add_cuda_dll_dirs", Mock())
    monkeypatch.setitem(sys.modules, "numpy", Obj(zeros=Mock(), float32="float32"))
    monkeypatch.setitem(sys.modules, "pipecat.services.whisper.stt", Obj(WhisperSTTService=build))
    monkeypatch.setitem(sys.modules, "pipecat.transcriptions.language", Obj(Language=Obj(JA="ja")))
    monkeypatch.setattr(bot, "_check_llm", AsyncMock(return_value=True))
    voice = Mock(return_value=Obj(synth=AsyncMock(return_value=b"\x00\x11"), voice_name="Japanese", close=Mock()))
    monkeypatch.setattr(bot, "_Sapi", voice)
    assert asyncio.run(bot.check()) is available
    assert devices == ["cpu"]
    assert voice.call_count == int(available)


@pytest.mark.parametrize("fail", [True, False])
def test_com_release_runs_once_on_the_voice_thread(monkeypatch, fail):
    from threading import get_ident

    events = []
    com = Obj(CoInitialize=lambda: events.append(("init", get_ident())),
              CoUninitialize=lambda: events.append(("release", get_ident())))

    def initialize(self):
        com.CoInitialize()
        self._com = com
        if fail:
            raise RuntimeError("cannot initialize")

    monkeypatch.setattr(bot._Sapi, "_init", initialize)
    if fail:
        with pytest.raises(RuntimeError, match="cannot initialize"):
            bot._Sapi("", 2)
    else:
        voice = bot._Sapi("", 2)
        voice.close()
        voice.close()
    worker = events[0][1]
    assert worker != get_ident()
    assert events == [("init", worker), ("release", worker)]


def test_bounded_read_after_file_grows(monkeypatch, tmp_path):
    path = tmp_path / "sample.py"
    path.write_bytes(b"short")
    reader = Mock()
    reader.__enter__ = Mock(return_value=reader)
    reader.__exit__ = Mock(return_value=False)
    reader.read.return_value = b"z" * 11
    monkeypatch.setattr(bot, "MAX_FILE_BYTES", 10)
    monkeypatch.setattr(type(path), "open", Mock(return_value=reader))
    assert bot._read_text(path) is None
    reader.read.assert_called_once_with(11)


@pytest.mark.parametrize("already_closed", [True, False])
def test_close_client_respects_pipecat_cleanup(already_closed):
    client = Obj(is_closed=lambda: already_closed, close=AsyncMock())
    asyncio.run(bot._close_client(client))
    assert client.close.await_count == int(not already_closed)


def test_closed_voice_never_uses_another_thread(monkeypatch):
    monkeypatch.setattr(bot._Sapi, "_init", lambda self: None)
    voice = bot._Sapi("", 0)
    voice.close()
    synth = Mock()
    monkeypatch.setattr(voice, "_synth", synth)
    with pytest.raises(RuntimeError, match="終了"):
        asyncio.run(voice.synth("閉じた後"))
    synth.assert_not_called()
