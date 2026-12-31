"""実際の Pipecat のツール呼び出しを検査。API 通信、音声デバイス、モデルは不要。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot


@pytest.mark.parametrize("provider", ["opencode", "claude"])
def test_pipecat_tool_dispatch(tmp_path, monkeypatch, provider):
    pytest.importorskip("pipecat")
    pytest.importorskip("anthropic" if provider == "claude" else "openai")
    from pipecat.frames.frames import (
        FunctionCallFromLLM,
        FunctionCallResultFrame,
        LLMContextFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection

    monkeypatch.setattr(bot, "ROOT", tmp_path)
    monkeypatch.setattr(bot, "LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("OPENCODE_API_KEY", "test-only")
    (tmp_path / "check.py").write_text("\n".join(f"line{i}" for i in range(1, 351)), encoding="utf-8")

    async def exercise():
        service = bot.make_llm()
        context = LLMContext(tools=[bot.search_code, bot.read_file, bot.list_files])
        results = []
        tasks = []

        async def broadcast(cls, **kwargs):
            if cls is FunctionCallResultFrame:
                results.append(cls(**kwargs))

        def start(coro, *args, **kwargs):
            task = asyncio.create_task(coro)
            tasks.append(task)
            return task

        async def completion(ctx):
            # モデルの出力だけを固定し、登録・引数の受け渡しと結果の生成にはライブラリを使う。
            assert ctx is context
            assert bot._inference_question.get() is service.question
            await service.run_function_calls([
                FunctionCallFromLLM(function_name="read_file", tool_call_id=f"item-{i}",
                                    arguments={"path": "check.py", "start": 300}, context=ctx)
                for i in range(5)
            ])

        worker = SimpleNamespace(app_resources=None, worker_runner=None)
        monkeypatch.setattr(type(service), "pipeline_worker", worker)
        monkeypatch.setattr(service, "create_task", start)
        monkeypatch.setattr(service, "broadcast_frame", broadcast)
        monkeypatch.setattr(service, "push_frame", AsyncMock())
        monkeypatch.setattr(service, "push_error", AsyncMock())
        monkeypatch.setattr(service, "_process_context", completion)
        monkeypatch.setattr(service, "_function_call_timeout_secs", None)
        try:
            service.begin_question()
            await service.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
            await asyncio.gather(*tasks)
            service.push_error.assert_not_awaited()
            assert len(results) == 5
            assert sum("300: line300" in r.result for r in results) == 4
            assert sum("4回" in r.result for r in results) == 1
            assert service.question.calls == 4 and not service.question.pending

            tasks.clear()
            results.clear()
            await service.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
            service.begin_question()
            await asyncio.gather(*tasks)
            service.push_error.assert_not_awaited()
            assert len(results) == 5 and all(r.properties.run_llm is False for r in results)
            assert service.question.calls == 0
        finally:
            client = getattr(service, "_client", None)
            if client is not None:
                await bot._close_client(client)
                assert client.is_closed()
                await bot._close_client(client)

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))
