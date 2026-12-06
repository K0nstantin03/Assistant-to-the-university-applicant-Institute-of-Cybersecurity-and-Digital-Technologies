"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import json
import statistics
import uuid
from pathlib import Path

from contracts import Chunk, LLMClient
from prompts import format_chunks
from llm_client import build_client
from orchestrator import Orchestrator

DATASET = Path(__file__).parent / "gold_dataset.json"

JUDGE_PROMPT = """Оцени ответ ассистента по трём независимым шкалам от 0 до 1.
faithfulness: все ли утверждения подтверждены переданными фрагментами? Обоснованный отказ допустим.
answer_relevance: насколько ответ решает вопрос с учётом эталона? Отказ при доступном ответе снижает оценку.
context_precision: доля найденных фрагментов, полезных для ответа на вопрос; при пустой выдаче 0.
Эталон нужен для проверки смысла, но не является найденным источником. Ссылки сами по себе ничего не доказывают.
Верни только JSON. Формат: {"faithfulness": 1, "answer_relevance": 0.5, "context_precision": 0.2, "comment": "Краткая причина по-русски"}
Значения в примере условны. Оцени конкретные данные самостоятельно."""


def judge(llm: LLMClient, question: str, answer: str, expected: str, chunks: list[Chunk]) -> dict:
    payload = {"question": question, "answer": answer, "expected": expected,
               "fragments": format_chunks(chunks)}
    messages = [{"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    for _ in range(3):
        raw = llm.generate(messages, temperature=0)
        try:
            verdict = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
            metrics = [verdict[k] for k in ("faithfulness", "answer_relevance", "context_precision")]
            if (all(type(v) in (float, int) and 0 <= v <= 1 for v in metrics)
                    and isinstance(verdict["comment"], str) and verdict["comment"].strip()):
                return verdict
        except (ValueError, KeyError, TypeError):
            pass
        messages.append({"role": "user", "content": "Повтори вердикт строго в указанном формате JSON."})
    raise ValueError(f"Некорректный вердикт судьи: {raw[:300]}")


def run() -> None:
    """Прогнать датасет и напечатать отчёт. Готово, менять не нужно."""
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) != 10 or any(not c["expected"].strip() for c in cases):
        raise ValueError("Для П6 нужны ровно 10 вопросов с эталонными ответами.")

    orchestrator = Orchestrator()
    judge_llm = build_client()
    scores: dict[str, list[float]] = {
        "faithfulness": [], "answer_relevance": [], "context_precision": []
    }

    try:
        for case in cases:
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит оценку
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])
            verdict = judge(judge_llm, case["question"], answer, case["expected"],
                            orchestrator.answer_context(session_id))

            orchestrator.reset(session_id)

            for metric in scores:
                scores[metric].append(float(verdict.get(metric, 0.0)))

            flag = "ПРОВЕРИТЬ" if float(verdict.get("faithfulness", 1)) < 0.5 else "ok"
            print(f"[{case['id']:>2}] {flag:<13} "
                  f"F={verdict.get('faithfulness')} "
                  f"AR={verdict.get('answer_relevance')} "
                  f"CP={verdict.get('context_precision')}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer}")
            print(f"     судья:  {verdict.get('comment', '')}\n")
    finally:
        orchestrator.close()

    print("--- Сводка ---")
    for metric, values in scores.items():
        if values:
            print(f"{metric:<18} {statistics.mean(values):.2f}")
    hallucinations = sum(1 for v in scores["faithfulness"] if v < 0.5)
    print(f"Оценок Faithfulness ниже 0.5: {hallucinations} из {len(cases)}")


if __name__ == "__main__":
    run()
