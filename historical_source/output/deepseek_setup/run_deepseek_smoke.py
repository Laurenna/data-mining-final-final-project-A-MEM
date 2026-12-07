"""DeepSeek transport adapter. Original A-MEM algorithms are not modified.

RunStopped deliberately inherits BaseException so upstream broad Exception
handlers cannot convert a budget/API failure into apparently valid memories.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


class RunStopped(BaseException):
    """Stop the experiment and keep its last completed checkpoint."""


class Session:
    def __init__(self, ledger_path: Path, max_calls: int, max_output_tokens: int):
        if max_calls < 1 or max_output_tokens < 1:
            raise ValueError("Call and output limits must be positive")
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.max_output_tokens = max_output_tokens
        self.phase = "unspecified"
        self.events = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.events.append(json.loads(line))

    def record(self, **event):
        event.update(timestamp=datetime.now(timezone.utc).isoformat(), phase=self.phase)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(event)

    def begin(self, model):
        attempts = sum(e["event"] == "attempt" for e in self.events)
        if attempts >= self.max_calls:
            raise RunStopped(f"已达到此实验累计调用上限 {self.max_calls}；未发送新请求。")
        call_id = attempts + 1
        # Persist BEFORE sending so a process interruption cannot erase an attempt.
        self.record(event="attempt", call_id=call_id, requested_model=model)
        return call_id

    def summary(self):
        responses = [e for e in self.events if e["event"] == "response"]
        attempts = [e for e in self.events if e["event"] == "attempt"]
        finished = {e.get("call_id") for e in self.events if e["event"] in ("response", "error")}
        return {
            "attempts": len(attempts),
            "successful_calls": len(responses),
            "prompt_tokens": sum(e.get("usage", {}).get("prompt_tokens", 0) or 0 for e in responses),
            "completion_tokens": sum(e.get("usage", {}).get("completion_tokens", 0) or 0 for e in responses),
            "token_usage_missing": sum(not e.get("usage") for e in responses),
            "unknown_outcome_attempts": sum(e["call_id"] not in finished for e in attempts),
            "errors": sum(e["event"] in ("error", "invalid_output") for e in self.events),
            "attempts_by_phase": dict(Counter(e["phase"] for e in attempts)),
            "max_calls": self.max_calls,
            "max_output_tokens": self.max_output_tokens,
            "billing_note": "Token usage from returned responses only; failed/interrupted requests may still incur charges. Check provider billing.",
        }


_session = None


def configure_session(ledger_path: Path, max_calls: int = 100, max_output_tokens: int = 1000):
    global _session
    _session = Session(ledger_path, max_calls, max_output_tokens)
    return _session


class DeepSeekController:
    def __init__(self, model: str, api_key=None):
        from openai import OpenAI
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key or key.strip() in {"your-key-here", "replace-me"}:
            raise RunStopped("未配置 DeepSeek key。先运行 configure_key.py；不要把 key 发到聊天里。")
        if _session is None:
            raise RuntimeError("Call configure_session before constructing a controller")
        self.model = model
        self.client = OpenAI(
            api_key=key,
            base_url="https://api.deepseek.com",
            max_retries=0,
            timeout=90.0,
        )

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7):
        from jsonschema import validate, ValidationError
        schema = response_format.get("json_schema", {}).get("schema")
        system = "You must respond with a JSON object."
        if schema:
            # DeepSeek JSON mode does not enforce an OpenAI strict JSON schema.
            # Include the existing schema in the prompt and validate it locally.
            system += " The JSON object must satisfy this schema: " + json.dumps(schema)
        call_id = _session.begin(self.model)
        start = time.monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=_session.max_output_tokens,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except Exception as exc:
            # Do not write exception text: SDK messages can contain request data.
            _session.record(event="error", call_id=call_id, error_type=type(exc).__name__,
                            status_code=getattr(exc, "status_code", None), seconds=time.monotonic() - start)
            raise RunStopped(f"API 请求失败（{type(exc).__name__}），已停止，无自动重试。请检查余额、模型权限或网络。") from None
        usage = response.usage.model_dump() if response.usage else {}
        choice = response.choices[0] if response.choices else None
        _session.record(event="response", call_id=call_id, returned_model=response.model,
                        usage=usage, seconds=time.monotonic() - start,
                        finish_reason=choice.finish_reason if choice else None)
        try:
            if choice is None or choice.finish_reason != "stop":
                raise ValueError("Incomplete response")
            content = choice.message.content
            obj = json.loads(content or "")
            if not isinstance(obj, dict):
                raise ValueError("Not a JSON object")
            if schema:
                validate(obj, schema)
        except (ValueError, TypeError, ValidationError):
            _session.record(event="invalid_output", call_id=call_id)
            raise RunStopped("模型输出为空、被截断或字段不符合要求；已停止，避免把失败结果写入记忆。") from None
        return content


def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="A-Mem DeepSeek 三条记忆试跑，不运行 LoCoMo 全量实验")
    parser.add_argument("--source-dir", required=True)
    args = parser.parse_args()
    source = Path(args.source_dir).expanduser().resolve()
    for name in ("memory_layer.py", "test_advanced.py", "load_dataset.py", "utils.py"):
        if not (source / name).is_file():
            parser.error("缺少文件：" + str(source / name))
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        parser.error("当前终端未设置 DEEPSEEK_API_KEY")
    import jsonschema
    sys.path.insert(0, str(source))
    out = Path(__file__).resolve().parent / "smoke_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session = configure_session(out / "usage.jsonl", max_calls=12, max_output_tokens=1500)
    try:
        import memory_layer
        memory_layer.OpenAIController = DeepSeekController
        from test_advanced import advancedMemAgent
        agent = advancedMemAgent("deepseek-flash", "openai", 3, 0.5)
        for text, date in [
            ("Speaker Alice says: I started rock climbing this weekend.", "2025-01-05"),
            ("Speaker Alice says: I bought climbing shoes today.", "2025-01-12"),
            ("Speaker Alice says: I signed up for an amateur climbing competition.", "2025-02-01"),
        ]:
            print("添加记忆：", text, flush=True)
            agent.add_memory(text, time=date)
        response, prompt, context = agent.answer_question(
            "What equipment did Alice buy for climbing?", 4, "climbing shoes")
        failures = dict(memory_layer.FAILURES)
        result = {"smoke_test_only": True, "question": "What equipment did Alice buy for climbing?",
                  "expected_answer": "climbing shoes", "response": json.loads(response),
                  "retrieved_context": context, "prompt": prompt,
                  "memories": [dict(note.__dict__) for note in agent.memory_system.memories.values()],
                  "failures": failures, "usage": session.summary()}
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        print("模型回答：", response)
        print("内部失败统计：", failures)
        print("结果位置：", out)
        print("这是功能试跑，不是论文分数复现。请检查回答和内部失败统计。")
    except RunStopped as exc:
        print("试跑停止：", str(exc))
        raise SystemExit(1)
    finally:
        print("调用用量：", json.dumps(session.summary(), ensure_ascii=False))


if __name__ == "__main__":
    main()
