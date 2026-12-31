import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock

import pytest

import bot


class Provider:
    def __init__(self, **kwargs):
        self.started = []

    async def process_frame(self, frame, direction):
        if frame.wait:
            frame.entered.set()
            await frame.wait.wait()
        await self.run_function_calls(frame.calls)

    async def run_function_calls(self, function_calls):
        self.started.extend(call.tool_call_id for call in function_calls)


class Session(bot._QuestionLLM, Provider):
    pass


def frame(*ids, wait=None):
    return Obj(wait=wait, entered=asyncio.Event(), calls=[Obj(tool_call_id=i) for i in ids])


def params(session, call_id):
    return Obj(llm=session, tool_call_id=call_id, result_callback=AsyncMock())


@pytest.fixture
def result_properties(monkeypatch):
    monkeypatch.setitem(sys.modules, "pipecat.frames.frames", Obj(FunctionCallResultProperties=Obj))


def test_interruption_before_and_after_tool_start(monkeypatch, result_properties):
    async def exercise():
        # 応答生成中に話し始めたときは、古い応答が呼ぶツールの実行自体を止める。
        session = Session()
        stale = frame("outdated", wait=asyncio.Event())
        generation = asyncio.create_task(session.process_frame(stale, None))
        await stale.entered.wait()
        session.begin_question()
        stale.wait.set()
        await generation
        assert not session.started

        # 古い質問の読み込みの完了と、キューで待っていた調査を、新しい質問の後まで遅らせる。
        await session.process_frame(frame("reading", "queued"), None)
        running = params(session, "reading")
        queued = params(session, "queued")
        entered = asyncio.Event()
        release = asyncio.Event()

        async def to_thread(func, value):
            if value == "reading":
                entered.set()
                await release.wait()
            return func(value)

        monkeypatch.setattr(bot.asyncio, "to_thread", to_thread)
        read = Mock(return_value="前の調査の本文")
        old = asyncio.create_task(bot._tool_result(running, read, "reading"))
        await entered.wait()
        session.begin_question()
        await session.process_frame(frame("new"), None)
        current = params(session, "new")
        await bot._tool_result(current, str, "新しい答え")
        current.result_callback.assert_awaited_once_with("新しい答え")
        release.set()
        await old
        await bot._tool_result(queued, read, "queued")
        read.assert_called_once_with("reading")
        assert session.question.calls == 1
        for old_call in (running, queued):
            old_call.result_callback.assert_awaited_once()
            args = old_call.result_callback.call_args
            assert "前の調査の本文" not in args.args[0]
            assert args.kwargs["properties"].run_llm is False
        assert bot._inference_question.get() is None

    asyncio.run(asyncio.wait_for(exercise(), timeout=3))


def test_parallel_budget_belongs_to_one_question_and_session(monkeypatch):
    async def exercise():
        one, two = Session(), Session()
        ids = list("abcdef")
        await one.process_frame(frame(*ids[:3]), None)
        await one.process_frame(frame(*ids[3:]), None)
        await two.process_frame(frame("a"), None)
        batch = [params(one, i) for i in ids]
        other = params(two, "a")
        running = 0
        all_started = asyncio.Event()

        async def to_thread(func, *args):
            nonlocal running
            running += 1
            if running == 5:
                all_started.set()
            await all_started.wait()
            return func(*args)

        monkeypatch.setattr(bot.asyncio, "to_thread", to_thread)
        work = Mock(return_value="done")
        await asyncio.gather(*(bot._tool_result(p, work) for p in [*batch, other]))
        assert work.call_count == 5
        assert one.question.calls == 4 and two.question.calls == 1
        other.result_callback.assert_awaited_once_with("done")
        assert sum("4回" in call.result_callback.call_args.args[0] for call in batch) == 2
        assert all(call.result_callback.await_count == 1 for call in batch)
        assert not one.question.pending
        one.begin_question()
        await one.process_frame(frame("new"), None)
        await bot._tool_result(params(one, "new"), work)
        assert one.question.calls == 1 and work.call_count == 6

    asyncio.run(asyncio.wait_for(exercise(), timeout=3))


@pytest.mark.parametrize("provider", ["opencode", "claude"])
def test_both_providers_use_question_budget(monkeypatch, provider):
    monkeypatch.setattr(bot, "LLM_PROVIDER", provider)
    monkeypatch.setattr(bot, "_tree", lambda: "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("OPENCODE_API_KEY", "test-only")
    monkeypatch.setattr(Provider, "Settings", Obj, raising=False)
    monkeypatch.setitem(sys.modules, "pipecat.services.openai.llm", Obj(OpenAILLMService=Provider))
    monkeypatch.setitem(sys.modules, "pipecat.services.anthropic.llm", Obj(AnthropicLLMService=Provider))
    service = bot.make_llm()
    asyncio.run(service.process_frame(frame("code"), None))
    assert service.question.pending == {"code"}
    service.begin_question()
    assert not service.question.pending


def test_keep_results_paired_across_history_boundary():
    messages = [{"role": "system", "content": "instructions"}]
    for i in range(12):
        messages.append({"role": "user", "content": str(i)})
        messages.append({"role": "assistant", "tool_calls": [{"id": str(i)}]})
        if i == 1:
            continue
        messages.append({"role": "tool", "tool_call_id": str(i), "content": "result"})
    messages.append({"role": "tool", "tool_call_id": "1", "content": "late"})
    bot._trim_history(messages)
    assert messages[0]["role"] == "system"
    assert [m["content"] for m in messages if m["role"] == "user"] == list(map(str, range(2, 12)))
    calls = [m["tool_calls"][0]["id"] for m in messages if m["role"] == "assistant"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == calls


@pytest.mark.parametrize("value,expected,warn", [
    ("", 2, True), ("abc", 2, True), ("-11", -10, True), ("11", 10, True), ("4", 4, False),
])
def test_rate_after_argument_parsing(monkeypatch, value, expected, warn):
    # ヘルプは設定の読み込みで失敗しない。別プロセスでモジュールの取り込みから確認する。
    result = subprocess.run([sys.executable, bot.__file__, "--help"], check=True, capture_output=True,
                            env={**os.environ, "TTS_RATE": value}, timeout=10)
    assert result.returncode == 0 and b"--check" in result.stdout
    assert b"TTS_RATE" not in result.stderr
    monkeypatch.setattr(sys, "argv", ["bot.py", "--check"])
    monkeypatch.setattr(bot, "logger", Mock())
    monkeypatch.setattr(bot, "LLM_PROVIDER", "opencode")
    monkeypatch.setattr(bot, "TTS_RATE", 2)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-only")
    monkeypatch.setenv("TTS_RATE", value)
    monkeypatch.setattr(bot, "check", AsyncMock(return_value=True))
    with pytest.raises(SystemExit) as stopped:
        bot.main()
    assert stopped.value.code == 0 and bot.TTS_RATE == expected
    assert bot.logger.warning.called == warn
    assert bot.logger.info.call_args.args[-1] == expected
