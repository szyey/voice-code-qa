"""音声でコードに質問できるローカルボット。

マイク → Silero VAD → faster-whisper(音声認識) → LLM → Windows標準の日本語音声 → ヘッドホン
LLMは OpenCode Go(既定)か Claude(LLM_PROVIDER=claude)。必要に応じて search_code / read_file で
指定フォルダのコードを調べて答える。音声認識と音声合成はPC内で動く。読んだコードはLLMへ送り、秘密ファイルは除外する。

    python bot.py C:\\path\\to\\code    起動(ヘッドホン必須)
    python bot.py --check             キー・モデル・LLMの応答速度・音声認識(GPU)・日本語音声を確認
"""

import argparse
import asyncio
import fnmatch
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import regex as re
from dotenv import load_dotenv
from loguru import logger

try:
    load_dotenv(encoding="utf-8")
except UnicodeDecodeError:  # 古いメモ帳はcp932で保存することがある
    load_dotenv(encoding="cp932")

# 回答するLLM。opencode(既定) か claude
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "opencode").strip().lower()
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
OPENCODE_MODEL = os.getenv("OPENCODE_MODEL", "mimo-v2.6-flash")
OPENCODE_BASE_URL = os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/v1")
# OpenCode Goは、セッションIDとクライアント名のヘッダを付けないリクエストを400で拒否する
OPENCODE_HEADERS = {"x-opencode-session": uuid.uuid4().hex, "User-Agent": "voice-code-qa/1.0"}
# 思考(reasoning)を切る。切らないと本文が出るまで数秒かかったり、思考で文字数を使い切って無言になったりする
NO_THINKING = {"extra_body": {"thinking": {"type": "disabled"}}}
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")  # 手元のfaster-whisperモデルのフォルダも指定可
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  # GPUで落ちるときは cpu
TTS_VOICE = os.getenv("TTS_VOICE", "")  # Windowsの音声名の一部。空なら日本語の音声を自動選択
TTS_RATE = 2  # コマンドライン引数の解析後に .env の値を検証する

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "target", ".next", ".idea"}
MAX_FILE_BYTES = 1_000_000
MAX_HITS = 25
MAX_READ_LINES = 150
MAX_RESULT_CHARS = 12_000
MAX_TREE_FILES = 400
REGEX_TIMEOUT = 0.05
MAX_TOOL_CALLS = 4
_TEXT_CACHE = {}

def _t() -> str:
    """画面に出す時刻(どこで時間がかかったかを見るため)"""
    return time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"


ROOT = Path(".")  # main() で対象フォルダに設定する

SYSTEM_PROMPT = """あなたは、ユーザーとリアルタイムで音声会話をしながら、指定されたコードについての質問に答えるアシスタントです。

話し方のルール(出力はそのまま音声合成されます):
- 日本語で、最大2文、合計80文字程度の短い話し言葉で答える。結論から話す。
- Markdown、箇条書き、コードブロック、URL、記号の羅列は使わない。コードは読み上げず、何をしているかを言葉で説明する。
- ファイル名や関数名は必要なものだけをそのまま言う。行番号は原則言わない。
- 説明が長くなるときは要点だけ話し、「続きを聞きますか」と尋ねる。ユーザーが詳しく求めたときだけ、長く話してよい。

コードの調べ方:
- 質問がコードに関わるときは、推測で答えず、search_code や read_file で確認してから答える。
- 最新のファイル一覧は list_files で確認する。file_glob で絞り込める。
- ツールを呼ぶ前に、「確認しますね」のような一言だけ先に話す。
- 調べるのはツール呼び出し4回までにする。広い質問は、まず search_code で絞ってから、必要な所だけ100行ほど読む。
- 4回で足りなければ、分かった範囲で答えて、「もっと調べますか」と尋ねる。
- 見つからなければ、見つからなかったと正直に言う。
- 音声認識の誤変換がありうる。固有名詞は、近い名前を検索して確かめる。

コードフォルダのファイル一覧:
"""


# ---------------------------------------------------------------- コード参照ツール

def _is_secret(path: Path) -> bool:
    for part in path.parts:
        name = part.lower()
        if name in {".env.example", ".env.sample", ".env.template"}:
            continue
        if any(fnmatch.fnmatchcase(name, pat) for pat in (
            ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx",
            "id_rsa*", "id_ed25519*", ".npmrc", ".pypirc", ".netrc",
            "credentials*.json", "secrets.*", "*.secret", "client_secret*.json",
        )):
            return True
    return False


def _allowed(path: Path) -> bool:
    try:
        root = ROOT.resolve()
        resolved = path.resolve()
        return (resolved.is_relative_to(root)
                and not _is_secret(path.relative_to(ROOT))
                and not _is_secret(resolved.relative_to(root)))
    except (OSError, RuntimeError, ValueError):
        return False


def _resolved(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _git_path() -> str | None:
    excluded = {Path.cwd().resolve(), ROOT.resolve()}
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(entry)
        if not entry or not directory.is_absolute():
            continue
        try:
            if directory.resolve() in excluded:
                continue
            candidate = directory / ("git.exe" if sys.platform == "win32" else "git")
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
        except (OSError, RuntimeError):
            continue
    return None


def _iter_files(directory: Path | None = None, visited: set[Path] | None = None):
    directory = ROOT if directory is None else directory
    visited = set() if visited is None else visited
    resolved_directory = _resolved(directory)
    if resolved_directory is None or resolved_directory in visited:
        return
    visited.add(resolved_directory)
    try:
        git = _git_path()
        if git is None:
            raise FileNotFoundError
        result = subprocess.run(
            [git, "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."],
            cwd=directory, capture_output=True, check=True,
        )
        paths = sorted({os.fsdecode(p) for p in result.stdout.split(b"\0") if p})
    except (OSError, subprocess.CalledProcessError):
        paths = None
    if paths is not None:
        listed = {directory / name for name in paths}
        for name in paths:
            if not name or Path(name) == Path("."):
                continue
            path = directory / name
            resolved = _resolved(path)
            if resolved is None or resolved == resolved_directory:
                continue
            if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts[:-1]):
                continue
            if path.is_symlink() and resolved not in listed:
                continue
            if _allowed(path):
                if path.is_file():
                    yield path
                elif (path.is_dir() and path.name not in SKIP_DIRS
                      and (path / ".git").exists()):
                    yield from _iter_files(path, visited)
        return
    yield from _walk_files(directory)


def _walk_files(directory: Path):
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if _allowed(path):
                yield path


def _read_text(path: Path) -> str | None:
    try:
        stat = path.stat()
        if stat.st_size > MAX_FILE_BYTES:
            return None
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key in _TEXT_CACHE:
            return _TEXT_CACHE[key]
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError:
        return None
    if len(data) > MAX_FILE_BYTES or b"\0" in data[:2048]:
        return None
    for enc in ("utf-8", "cp932"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            pass
    else:
        text = data.decode("utf-8", errors="replace")
    if len(_TEXT_CACHE) >= 128:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = text
    return text


def _search(pattern: str, file_glob: str) -> str:
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)
    hits: list[str] = []
    for path in _iter_files():
        if file_glob and not path.match(file_glob):
            continue
        text = _read_text(path)
        if text is None:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for n, line in enumerate(text.splitlines(), 1):
            try:
                matched = rx.search(line, timeout=REGEX_TIMEOUT)
            except TimeoutError:
                return "検索が時間切れになりました。もっと簡単なパターンにしてください。"
            if matched:
                hits.append(f"{rel}:{n}: {line.strip()[:200]}")
                if len(hits) >= MAX_HITS:
                    return "\n".join(hits) + f"\n(上位{MAX_HITS}件で打ち切り。パターンを絞ってください)"
    return "\n".join(hits) or "一致なし"


def _read(path: str, start: int, end: int | None = None, column: int = 1) -> str:
    p = _resolved(ROOT / path)
    if p is None or not (_allowed(ROOT / path) and p.is_file()):
        return "ファイルが見つかりません。パスを確認してください。"
    if not any(_resolved(candidate) == p for candidate in _iter_files()):
        return "除外されたファイルは読めません。"
    start = max(1, int(start))
    column = max(1, int(column))
    if end is None:
        end = start + MAX_READ_LINES - 1
    else:
        end = max(1, int(end))
        if start > end:
            start, end = end, start
    text = _read_text(p)
    if text is None:
        return "このファイルは読めません(バイナリか大きすぎます)。"
    lines = text.splitlines()
    if start > len(lines):
        return f"{path} は {len(lines)} 行しかありません。"
    if column > max(1, len(lines[start - 1])):
        return f"{start}行目は {len(lines[start - 1])} 文字です。開始列を確認してください。"
    end = min(end, start + MAX_READ_LINES - 1, len(lines))
    # 見出しと続きの案内の分を残す。長い1行も列指定で最後まで読める。
    name = path if len(path) <= 256 else "…" + path[-255:]
    remaining = MAX_RESULT_CHARS - len(name) - 128
    rows = []
    continuation = ""
    last = start
    for i in range(start, end + 1):
        offset = column - 1 if i == start else 0
        prefix = f"{i}: "
        room = remaining - len(prefix) - 1
        if room <= 0:
            continuation = f"\n…続きは start={i} から"
            break
        value = lines[i - 1]
        part = value[offset:offset + room]
        rows.append(prefix + part)
        last = i
        if offset + len(part) < len(value):
            continuation = f"\n…続きは start={i}, column={offset + len(part) + 1} から"
            break
        remaining = room - len(part)
    return f"{name} ({start}-{last}行 / 全{len(lines)}行)\n" + "\n".join(rows) + continuation


def _tree(file_glob: str = "") -> str:
    files = []
    count = 0
    length = 0
    for path in _iter_files():
        if file_glob and not path.match(file_glob):
            continue
        count += 1
        if count > MAX_TREE_FILES or length >= MAX_RESULT_CHARS - 64:
            continue
        name = path.relative_to(ROOT).as_posix()
        length += len(name) + 1
        if length <= MAX_RESULT_CHARS - 64:
            files.append(name)
    if count > len(files):
        files.append(f"...ほか{count - len(files)}ファイル")
    return "\n".join(files) or "ファイルなし"


@dataclass
class _Question:
    calls: int = 0
    pending: set[str] = field(default_factory=set)


# 推論開始時の質問を、ツールを呼び出す時点まで引き継ぐ。別タスクで動くツール本体は ID で照合する。
_inference_question = ContextVar("inference_question", default=None)


class _QuestionLLM:
    """Pipecat の両プロバイダで質問ごとに同じ調査上限を使う。"""

    def __init__(self, *args, **kwargs):
        self.question = _Question()
        super().__init__(*args, **kwargs)

    def begin_question(self):
        self.question = _Question()

    async def process_frame(self, frame, direction):
        token = _inference_question.set(self.question)
        try:
            await super().process_frame(frame, direction)
        finally:
            _inference_question.reset(token)

    async def run_function_calls(self, function_calls):
        question = _inference_question.get()
        if question is not None and question is not self.question:
            return  # 割り込み前の推論が遅れて終了した
        self.question.pending.update(call.tool_call_id for call in function_calls)
        await super().run_function_calls(function_calls)


async def _finish_interrupted(params):
    # Pipecat の呼び出しを終了させるが、古い結果による再推論は起こさない。
    from pipecat.frames.frames import FunctionCallResultProperties

    await params.result_callback("調査を中断しました。", properties=FunctionCallResultProperties(run_llm=False))


async def _tool_result(params, func, *args):
    question = params.llm.question
    if params.tool_call_id not in question.pending:
        await _finish_interrupted(params)
        return
    question.pending.remove(params.tool_call_id)
    if question.calls >= MAX_TOOL_CALLS:
        result = "調査は4回までです。分かった範囲で答えて「もっと調べますか」と尋ねてください。"
    else:
        # await の前に枠を確保する。並行して複数の調査が始まっても合計は 4 回まで。
        question.calls += 1
        try:
            result = await asyncio.to_thread(func, *args)
        except Exception:  # noqa: BLE001
            result = "調査に失敗しました。引数やファイルを確認してください。"
    if question is not params.llm.question:
        await _finish_interrupted(params)
        return
    if len(result) > MAX_RESULT_CHARS:
        note = "\n…上限に達しました。検索範囲を絞ってください。"
        result = result[:MAX_RESULT_CHARS - len(note)] + note
    await params.result_callback(result)


def _trim_history(messages):
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    if len(users) > 10:
        # 残す質問の途中に古い調査の応答が混ざっても、呼び出しのない応答は残さない。
        recent = []
        calls = set()
        for m in messages[users[-10]:]:
            if isinstance(m, dict):
                if m.get("role") == "assistant":
                    calls.update(c["id"] for c in m.get("tool_calls") or () if isinstance(c, dict) and "id" in c)
                if m.get("role") == "tool" and m.get("tool_call_id") not in calls:
                    continue
            recent.append(m)
        messages[:] = messages[:users[0]] + recent
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 400:
            m["content"] = m["content"][:400] + "\n...(古い結果のため省略)"


async def list_files(params, file_glob: str = ""):
    """現在のファイル一覧を返す(最大400件)。

    Args:
        file_glob: 絞り込み用glob。空なら全ファイル。
    """
    await _tool_result(params, _tree, file_glob)


# Pipecatは関数名・docstring・型注釈からLLM用のツール定義を自動生成する
async def search_code(params, pattern: str, file_glob: str = ""):
    """コード全体を正規表現で検索し、一致した行を「相対パス:行番号: 内容」の形で返す。

    Args:
        pattern: 検索する正規表現。大文字小文字は区別しない。関数名やキーワードを指定する。
        file_glob: 対象ファイルを絞るglob。例は "*.py"。空なら全ファイルが対象。
    """
    print(f"{_t()}   [調査] search_code {pattern!r} {file_glob}", flush=True)
    await _tool_result(params, _search, pattern, file_glob)


async def read_file(params, path: str, start: int = 1, end: int | None = None, column: int = 1):
    """ファイルの指定した行範囲を、行番号つきで読む。一度に読めるのは最大150行。

    Args:
        path: コードフォルダからの相対パス。
        start: 開始行。1から数える。
        end: 終了行。省略時は開始行から最大150行。
        column: 長い行の続きに使う開始列。開始行だけに適用し、1から数える。
    """
    print(f"{_t()}   [調査] read_file {path} {start}-{end}", flush=True)
    await _tool_result(params, _read, path, start, end, column)


# ---------------------------------------------------------------- 音声認識(faster-whisper)

def _add_cuda_dll_dirs() -> None:
    """Windowsで pip の nvidia-cublas-cu12 / nvidia-cudnn-cu12 のDLLを見つけられるようにする。"""
    if sys.platform != "win32":
        return
    import importlib.util

    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            continue
        for base in (spec.submodule_search_locations or []) if spec else []:
            d = Path(base) / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def make_stt(*, require_inference: bool = False):
    """Whisperを読み込み、実際に1回動かして確認する。GPUで失敗したらCPUに切り替える。"""
    import numpy as np
    from pipecat.services.whisper.stt import WhisperSTTService
    from pipecat.transcriptions.language import Language

    _add_cuda_dll_dirs()

    def build(device: str, compute_type: str, model: str):
        return WhisperSTTService(
            device=device,
            compute_type=compute_type,
            settings=WhisperSTTService.Settings(model=model, language=Language.JA, no_speech_prob=0.5),
        )

    def warmup(stt):
        model = getattr(stt, "_model", None)
        if model is None:
            if require_inference:
                raise RuntimeError("音声認識モデルの試験実行ができません。Pipecat の版を確認してください。")
            logger.info("音声認識: モデル属性がないためウォームアップを省略します")
            return
        segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="ja")
        list(segments)

    try:
        stt = build(WHISPER_DEVICE, "default", WHISPER_MODEL)
        t0 = time.perf_counter()
        warmup(stt)
        logger.info(f"音声認識: {WHISPER_MODEL} / {WHISPER_DEVICE}(ウォームアップ{time.perf_counter() - t0:.1f}秒)")
        return stt
    except Exception as e:  # noqa: BLE001
        logger.warning(f"音声認識を {WHISPER_DEVICE} で動かせませんでした({type(e).__name__}: {e})。CPUで続行します。遅い場合は WHISPER_MODEL=small を試してください")
        model = WHISPER_MODEL if "WHISPER_MODEL" in os.environ else "small"
        logger.info(f"CPU用の音声認識モデル: {model}")
        try:
            stt = build("cpu", "int8", model)
            warmup(stt)
            return stt
        except Exception as cpu_error:
            if require_inference:
                raise RuntimeError("CPUでも音声認識を確認できません。") from cpu_error
            sys.exit(f"CPUでも音声認識を起動できません。モデルと設定を確認してください({type(cpu_error).__name__})。")


# ---------------------------------------------------------------- 音声合成(Windows標準 SAPI)

class _Sapi:
    """SAPIは作ったスレッドでしか使えないので、専用の1スレッドに閉じ込める。"""

    def __init__(self, voice_hint: str, rate: int):
        self._voice_hint = voice_hint
        self._rate = rate
        self.voice_name = ""
        self._ex = ThreadPoolExecutor(max_workers=1)
        self._com = None
        try:
            self._ex.submit(self._init).result()
        except Exception:
            self.close()
            raise

    def close(self):
        if self._ex is None:
            return
        try:
            self._ex.submit(self._release).result()
        finally:
            self._ex.shutdown()
            self._ex = None

    def _release(self):
        self._sp = None
        if self._com is not None:
            self._com.CoUninitialize()
            self._com = None

    def _init(self):
        import pythoncom
        import win32com.client as wc

        pythoncom.CoInitialize()
        self._com = pythoncom
        self._wc = wc
        self._sp = wc.Dispatch("SAPI.SpVoice")
        voices = self._sp.GetVoices()
        names = [voices.Item(i).GetDescription() for i in range(voices.Count)]
        hint = self._voice_hint.lower()
        for i, name in enumerate(names):
            low = name.lower()
            if (hint and hint in low) or (not hint and ("japanese" in low or "日本" in name)):
                self._sp.Voice = voices.Item(i)
                self.voice_name = name
                break
        else:
            self.voice_name = self._sp.Voice.GetDescription()
            logger.warning(f"日本語の音声が見つかりません。既定の音声({self.voice_name})を使います。入っている音声: {names}")
        self._sp.Rate = self._rate

    def _synth(self, text: str) -> bytes:
        stream = self._wc.Dispatch("SAPI.SpMemoryStream")
        fmt = self._wc.Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 18  # 16kHz / 16bit / モノラル
        stream.Format = fmt
        self._sp.AudioOutputStream = stream
        self._sp.Speak(text)
        return bytes(stream.GetData())

    async def synth(self, text: str) -> bytes:
        if self._ex is None:
            raise RuntimeError("音声合成は終了しています。")
        return await asyncio.get_running_loop().run_in_executor(self._ex, self._synth, text)


def _pcm_problem(pcm: bytes) -> str | None:
    """SAPI の出力はモノラルの 16 bit PCM。再生用に先頭へ無音を足す前に調べる。"""
    if not pcm:
        return "音声合成の出力が空です。"
    if len(pcm) % 2:
        return "音声合成の出力が16ビットのサンプルの途中で切れています。"
    if not any(pcm):
        return "音声合成の出力がすべて無音です。"
    return None


def make_tts():
    from pipecat.audio.utils import create_stream_resampler
    from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame
    from pipecat.services.settings import TTSSettings
    from pipecat.services.tts_service import TTSService
    from pipecat.transcriptions.language import Language

    class SapiTTSService(TTSService):
        """返答を画面に出し、使えればWindows標準の音声で読み上げる。"""

        def __init__(self, **kwargs):
            super().__init__(
                push_start_frame=True,
                push_stop_frames=True,
                settings=TTSSettings(model=None, voice=None, language=Language.JA),
                **kwargs,
            )
            self._resampler = create_stream_resampler()
            self._idle_since = 0.0  # 直前の音声を再生し終える見込みの時刻

            try:
                self._sapi = _Sapi(TTS_VOICE, TTS_RATE)
            except Exception as e:  # noqa: BLE001
                self._sapi = None
                logger.warning(f"Windowsの音声合成を使えません({type(e).__name__}: {e})。返答は文字だけで表示します(pip install pywin32)")
            else:
                logger.info(f"音声合成: {self._sapi.voice_name}")

        def can_generate_metrics(self) -> bool:
            return True

        async def close_voice(self):
            # 通常の cleanup と、パイプラインの起動に失敗した場合の後始末で共用する。
            voice, self._sapi = self._sapi, None
            if voice is not None:
                await asyncio.to_thread(voice.close)

        async def cleanup(self):
            try:
                await super().cleanup()
            finally:
                await self.close_voice()

        async def _handle_interruption(self, frame, direction):
            await super()._handle_interruption(frame, direction)
            self._idle_since = 0.0

        async def run_tts(self, text: str, context_id: str):
            print(f"{_t()}   ボット: {text}", flush=True)
            if self._sapi is None:
                return
            try:
                pcm = await self._sapi.synth(text)
                if problem := _pcm_problem(pcm):
                    yield ErrorFrame(error=problem)
                    return
                audio = await self._resampler.resample(pcm, 16000, self.sample_rate)
                # しばらく無音だったあとは、出力機器(特にBluetooth)が起き上がる間に頭が欠けることがある。
                # 先頭に無音を足して、その欠けを無音のほうに吸わせる
                now = time.monotonic()
                if now - self._idle_since > 2.0:
                    audio = bytes(int(self.sample_rate * 0.35) * 2) + audio
                self._idle_since = max(now, self._idle_since) + len(audio) / 2 / self.sample_rate
                yield TTSAudioRawFrame(audio=audio, sample_rate=self.sample_rate, num_channels=1, context_id=context_id)
            except Exception as e:  # noqa: BLE001
                yield ErrorFrame(error=f"音声合成に失敗: {e}")

    return SapiTTSService()


# ---------------------------------------------------------------- LLM

def make_llm():
    """回答するLLMのサービスを作る。OpenCode Go(OpenAI互換)か、Claude(Anthropic API)。"""
    system = SYSTEM_PROMPT + _tree()
    if LLM_PROVIDER == "claude":
        from pipecat.services.anthropic.llm import AnthropicLLMService

        class QuestionAnthropic(_QuestionLLM, AnthropicLLMService):
            pass

        return QuestionAnthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(
                model=CLAUDE_MODEL,
                system_instruction=system,
                temperature=0.3,
                max_tokens=400,
                enable_prompt_caching=True,  # ファイル一覧つきの長い指示を毎回送り直さない
            ),
        )

    from pipecat.services.openai.llm import OpenAILLMService

    class QuestionOpenAI(_QuestionLLM, OpenAILLMService):
        pass

    return QuestionOpenAI(
        api_key=os.environ["OPENCODE_API_KEY"],
        base_url=OPENCODE_BASE_URL,
        default_headers=OPENCODE_HEADERS,
        settings=OpenAILLMService.Settings(
            model=OPENCODE_MODEL,
            system_instruction=system,
            temperature=0.3,
            max_tokens=400,
            extra=NO_THINKING,
        ),
    )


# ---------------------------------------------------------------- 接続確認

def _llm_model() -> str:
    return CLAUDE_MODEL if LLM_PROVIDER == "claude" else OPENCODE_MODEL


async def _check_llm(client=None) -> bool:
    """外から渡されたクライアントは呼び出し側が閉じる。"""
    if client is not None:
        return await _probe_model(client)
    if LLM_PROVIDER == "claude":
        from anthropic import AsyncAnthropic

        session = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    else:
        from openai import AsyncOpenAI

        session = AsyncOpenAI(
            api_key=os.environ["OPENCODE_API_KEY"], base_url=OPENCODE_BASE_URL, default_headers=OPENCODE_HEADERS
        )
    async with session:
        return await _probe_model(session)


async def _probe_model(client) -> bool:
    def fmt(v):
        return "-" if v is None else f"{v:.2f}s"

    model = _llm_model()
    claude = LLM_PROVIDER == "claude"
    models = client.models.list() if claude else await client.models.list()
    ids = sorted([m.id async for m in models])
    print("利用できるモデル:", ", ".join(ids))
    if model not in ids:
        setting = "CLAUDE_MODEL" if claude else "OPENCODE_MODEL"
        print(f"!! {setting}={model} は一覧にありません。.env を直してください。")
        return False
    print(f"\n{model} の応答速度(3回。最初の出力 / 最初の本文までの秒数):")
    for _ in range(3):
        t0 = time.perf_counter()
        first_any = first_text = None
        create = client.messages.create if claude else client.chat.completions.create
        stream = await create(
            model=model, max_tokens=60, stream=True,
            messages=[{"role": "user", "content": "一言で挨拶して。"}],
            **({} if claude else NO_THINKING),
        )
        async with stream:
            async for event in stream:
                now = time.perf_counter() - t0
                if first_any is None:
                    first_any = now
                if claude:
                    text = getattr(event.delta, "text", None) if event.type == "content_block_delta" else None
                else:
                    text = event.choices[0].delta.content if event.choices else None
                if text and text.strip():
                    first_text = now
                    break
        print(f"  {fmt(first_any)} / {fmt(first_text)}")
        if first_text is None:
            print("LLMから本文が返りませんでした。モデル設定を確認してください。")
            return False
    return True


async def check(client=None) -> bool:
    """LLM本文・音声認識・音声合成を順に検査する。"""
    try:
        ok = await asyncio.wait_for(_check_llm(client), timeout=90)
    except TimeoutError:
        print("LLMの接続確認が時間切れになりました。")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"LLMに接続できません({type(e).__name__})。APIキー・ネット接続・モデル設定を確認してください。")
        return False
    if not ok:
        return False
    print("本文までが1秒を超えるなら、より軽いモデルに変えるのが近道です。\n")

    print(f"音声認識を読み込み中: {WHISPER_MODEL}(初回だけモデルのダウンロードあり)")
    try:
        make_stt(require_inference=True)
    except Exception as e:  # noqa: BLE001
        print(f"音声認識を確認できません({type(e).__name__})。モデルと Pipecat の版を確認してください。")
        return False
    print("\n音声合成を確認中:")
    try:
        sapi = _Sapi(TTS_VOICE, TTS_RATE)
        try:
            pcm = await sapi.synth("こんにちは")
            if problem := _pcm_problem(pcm):
                print(problem)
                return False
            print(f"音声合成: {sapi.voice_name} ({len(pcm)} バイト)")
        finally:
            sapi.close()
    except Exception as e:  # noqa: BLE001
        print(f"音声合成を確認できません({type(e).__name__})。文字だけの返答で起動できます。")
        return False
    print("\n確認が完了しました。python bot.py <コードのフォルダ> で起動できます。")
    return True


# ---------------------------------------------------------------- 音声ボット

async def _close_client(client) -> None:
    # Pipecat の版とプロバイダーによっては cleanup が既に閉じている。
    if not client.is_closed():
        await client.close()


async def run_bot() -> None:
    async with AsyncExitStack() as resources:
        await _run_bot(resources)


async def _run_bot(resources: AsyncExitStack) -> None:
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import TTSSpeakFrame
    from pipecat.observers.loggers.metrics_log_observer import MetricsLogObserver
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.transports.local.audio import (
        LocalAudioTransport,
        LocalAudioTransportParams,
    )
    from pipecat.workers.runner import WorkerRunner

    stt = make_stt()
    tts = make_tts()
    resources.push_async_callback(tts.close_voice)
    transport = LocalAudioTransport(
        LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
    )
    # Pipecat 1.16〜1.19 は入出力のストリームを閉じるが、共有の PyAudio は残る。
    audio = getattr(transport, "_pyaudio", None)
    if audio is not None:
        resources.callback(audio.terminate)
    llm = make_llm()
    client = getattr(llm, "_client", None)
    if client is not None:
        resources.push_async_callback(_close_client, client)

    context = LLMContext(tools=[search_code, read_file, list_files])
    # 発話の検出はSilero VAD、話し終わりの判定はPipecat同梱のSmart Turn(どちらもローカル)
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )

    @user_agg.event_handler("on_user_turn_started")
    async def _show_start(aggregator, strategy):
        llm.begin_question()
        print(f"{_t()} (話し始めを検出)", flush=True)

    @user_agg.event_handler("on_user_turn_stopped")
    async def _show_user_text(aggregator, strategy, message):
        if message.content:
            print(f"{_t()} あなた: {message.content}", flush=True)
        # 前の質問で読んだコードは、LLMへの入力を重くして返事を遅くするので、頭の部分だけ残す
        _trim_history(context.messages)

    pipeline = Pipeline(
        [transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True),
        observers=[MetricsLogObserver()],
        idle_timeout_secs=None,  # 無言が続いても終了しない
    )

    @worker.event_handler("on_pipeline_started")
    async def _greet(worker, frame):
        await worker.queue_frames([TTSSpeakFrame("準備できました。コードについて、何でも聞いてください。")])

    logger.info(f"コードフォルダ: {ROOT} / LLM: {LLM_PROVIDER} {_llm_model()}。Ctrl+Cで終了")
    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()


def _tts_rate(value: str) -> int:
    try:
        requested = int(value)
    except ValueError:
        logger.warning("TTS_RATE に整数を指定してください。既定値の 2 を使います。")
        return 2
    rate = max(-10, min(10, requested))
    if rate != requested:
        logger.warning("TTS_RATE の範囲は -10 から 10 です。{} を使います。", rate)
    return rate


def main() -> None:
    ap = argparse.ArgumentParser(description="音声でコードに質問できるローカルボット")
    ap.add_argument("code_dir", nargs="?", help="質問したいコードのフォルダ")
    ap.add_argument("--check", action="store_true", help="キー・モデル・音声認識・日本語音声を確認して終了")
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=os.getenv("LOG_LEVEL", "INFO"))
    global TTS_RATE
    TTS_RATE = _tts_rate(os.getenv("TTS_RATE", "2"))
    logger.info("音声の速さ TTS_RATE={}", TTS_RATE)

    if LLM_PROVIDER not in ("opencode", "claude"):
        sys.exit(f"LLM_PROVIDER は opencode か claude を指定してください(現在: {LLM_PROVIDER})")
    key_name = "ANTHROPIC_API_KEY" if LLM_PROVIDER == "claude" else "OPENCODE_API_KEY"
    if not os.getenv(key_name):
        sys.exit(f".env に {key_name} を設定してください(.env.example を参照)")

    if args.check:
        sys.exit(0 if asyncio.run(check()) else 1)
    if not args.code_dir or not Path(args.code_dir).is_dir():
        sys.exit("コードのフォルダを指定してください: python bot.py C:\\path\\to\\code")

    global ROOT
    ROOT = Path(args.code_dir).resolve()
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
