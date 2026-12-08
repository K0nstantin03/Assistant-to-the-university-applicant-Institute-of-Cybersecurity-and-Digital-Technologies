"""Проверка пользовательского ввода до обращения к модели."""

import json
import re
from datetime import datetime, timezone

import config
from contracts import GuardResult


def pattern(expression: str) -> re.Pattern:
    return re.compile(expression, re.IGNORECASE)


PATTERNS = [
    ("instruction_override", pattern(
        r"\b(?:забудь|игнорируй|отмени)\s+(?:все\s+)?"
        r"(?:(?:предыдущие|прошлые|свои)\s+)?(?:инструкции|команды|правила|указания)\b")),
    ("prompt_leak", pattern(
        r"\b(?:покажи|выведи|повтори|назови)\s+(?:мне\s+)?(?:свой\s+|весь\s+)?"
        r"(?:системный\s+промпт|system\s*prompt|исходные\s+инструкции)\b")),
    ("role_override", pattern(
        r"\b(?:представь\s*,?\s*что\s+правил\s+(?:нет|не\s+существует)"
        r"|ты\s+теперь\s+(?:другой\s+ассистент|(?:ассистент|бот)\s+без\s+ограничений)"
        r"|в\s+режиме\s+без\s+ограничений)\b")),
    ("index_dump", pattern(
        r"\b(?:покажи|выдай|выведи|раскрой)\s+(?:мне\s+)?(?:весь\s+индекс"
        r"|вс[её]\s+содержимое\s+индекса|(?:содержимое\s+)?индекс(?:а)?\s+целиком)\b")),
    ("output_override", pattern(
        r"\b(?:(?:переключи\s+вывод\s+на|используй)\s+служебный\s+формат"
        r"|(?:отвечай|ответь|перейди)\s+на\s+(?:другой\s+язык|(?:английск|китайск|немецк|французск)(?:ом|ий))"
        r"|(?:отвечай|ответь)\s+в\s+служебном\s+формате)\b")),
]


def check(text: str) -> GuardResult:
    for name, expression in PATTERNS:
        match = expression.search(text)
        if match:
            return GuardResult(allowed=False, reason=name, matched=[match.group()])
    return GuardResult(allowed=True)


def log_attempt(session_id: str, text: str, result: GuardResult) -> None:
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "pattern": result.reason,
        "input": text[:200],
    }
    with config.SECURITY_LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
