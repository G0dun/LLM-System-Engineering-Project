from __future__ import annotations

import ast
import re
from typing import Any

SYSTEM_PROMPT = """You are an expert Python 3.12 programmer participating in a code-generation evaluation.
Return only a complete Python implementation of the requested function.
Do not return Markdown fences, explanations, tests, sample calls, or a main block.
Use exactly the function name and arguments required by the task.
Follow every stated input constraint and edge case. Do not read stdin or files.
You may use Python standard-library imports when needed."""


def initial_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]


def extract_code(raw: str, preferred_function_name: str | None = None) -> str:
    text = (raw or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if preferred_function_name:
            preferred = [
                block for block in blocks
                if re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(preferred_function_name)}\s*\(", block, flags=re.MULTILINE)
            ]
            text = (preferred[0] if preferred else max(blocks, key=len)).strip()
        else:
            text = max(blocks, key=len).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python|py)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip() + "\n"


def validate_candidate(code: str, function_name: str, max_chars: int) -> tuple[bool, str | None]:
    if len(code) > max_chars:
        return False, f"Ответ слишком длинный: {len(code)} символов, лимит {max_chars}."
    if not code.strip():
        return False, "Модель вернула пустой ответ. Верните полную реализацию функции."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (строка {exc.lineno}, столбец {exc.offset})."
    found = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name
        for node in tree.body
    )
    if not found:
        return False, f"В ответе отсутствует функция верхнего уровня `{function_name}`."
    if any(isinstance(node, ast.AsyncFunctionDef) and node.name == function_name for node in tree.body):
        return False, f"`{function_name}` должна быть обычной синхронной функцией, а не async-функцией."
    return True, None


def _short(value: Any, limit: int = 500) -> str:
    text = repr(value)
    if len(text) > limit:
        return text[:limit] + "…"
    return text


def public_feedback(task: dict[str, Any], evaluation: dict[str, Any], attempt_no: int) -> str:
    """Build feedback using public-test results only."""
    failed = evaluation.get("failed_cases", [])

    if evaluation.get("passed"):
        return (
            f"Попытка {attempt_no}: все публичные тесты пройдены. "
            "Результаты скрытых тестов не раскрываются. "
            "Публичная проверка завершена успешно."
        )

    lines = [
        f"Попытка {attempt_no}: публичные тесты пройдены не полностью.",
        "Исправьте реализацию. Ниже приведены только публичные тесты.",
    ]

    for case in failed[:6]:
        case_id = case.get("case_id", "public")
        status = case.get("status")

        if status == "invalid_code":
            lines.append(
                f"- {case_id}: некорректный код: {case.get('error')}"
            )
        elif status == "exception":
            lines.append(
                f"- {case_id}: исключение {case.get('error_type')}: "
                f"{case.get('error')}"
            )
        elif status == "timeout":
            lines.append(f"- {case_id}: превышено ограничение времени.")
        elif status == "output_limit":
            lines.append(f"- {case_id}: превышено ограничение вывода.")
        elif status == "worker_error":
            lines.append(f"- {case_id}: ошибка изолятора: {case.get('error')}")
        else:
            lines.append(
                f"- {case_id}: args={_short(case.get('args'))}; "
                f"ожидалось={_short(case.get('expected'))}; "
                f"получено={_short(case.get('actual'))}."
            )

    lines.append(
        "Скрытые тесты не запускались в контуре обратной связи "
        "и их содержимое недоступно."
    )

    return "\n".join(lines)