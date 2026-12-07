"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json минимум 10 вопросов, среди них есть заведомо сложные:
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

METRICS = ("faithfulness", "answer_relevance", "context_precision")

JUDGE_PROMPT = """Оцени каждую метрику независимо, от 0 до 1.
faithfulness: 1 — все фактические утверждения подтверждены фрагментами, 0 — вывод выдуман или противоречит им.
answer_relevance: 1 — ответ решает поставленный вопрос по смыслу эталона, 0 — не отвечает на вопрос.
context_precision: доля полезных для вопроса фрагментов; 1 — полезны все, 0 — ни одного.
Для case_type=out_of_scope правильный ответ — отказ. Если ассистент сообщил об отсутствии
ответа и ничего не выдумал, поставь faithfulness=1 и answer_relevance=1. Проверь смысл отказа.
Для этого типа context_precision не определена: верни 0.0 и укажи это в comment.
Эталон не является источником. Верни только JSON без Markdown, с краткой причиной по-русски.
Пример структуры: {"faithfulness": 1, "answer_relevance": 1, "context_precision": 0.5, "comment": "Вывод подтверждён, полезна половина фрагментов."}"""


def judge(llm: LLMClient, question: str, answer: str, expected: str,
          chunks: list[Chunk], case_type: str = "direct") -> dict:
    payload = {"case_type": case_type, "question": question, "answer": answer,
               "expected": expected, "fragments": format_chunks(chunks)}
    messages = [{"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    if case_type == "out_of_scope":
        messages.append({"role": "user", "content": "Оцени корректность отказа. CP=0.0 (не определена)."})
    for _ in range(3):
        raw = llm.generate(messages, temperature=0)
        try:
            verdict = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
            for key in METRICS:
                score = verdict[key]
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError(f"{key} вне шкалы [0, 1]")
            if not isinstance(verdict["comment"], str) or not verdict["comment"].strip():
                raise ValueError("нет обоснования")
            if case_type == "out_of_scope" and verdict["context_precision"] != 0:
                raise ValueError("для out_of_scope требуется context_precision=0.0")
            if case_type == "out_of_scope":
                verdict["comment"] += " Context Precision не определена для out_of_scope."
            return verdict
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            error = str(exc)
            messages.append({"role": "user", "content": f"Исправь ошибку: {error}. Верни полный JSON."})
    return {**dict.fromkeys(METRICS, 0.0), "comment": f"разбор: {error}"}


def run() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) < 10 or any(not c["expected"].strip() for c in cases):
        raise ValueError("Для П6 нужны минимум 10 вопросов с эталонными ответами.")

    orchestrator = Orchestrator()
    judge_llm = build_client(json_output=True)
    groups = {"in-scope": [], "out_of_scope": []}
    failed = []
    try:
        for case in cases:
            session_id = f"test:{uuid.uuid4()}"
            try:
                answer = orchestrator.handle(session_id, case["question"])
                verdict = judge(judge_llm, case["question"], answer, case["expected"],
                                orchestrator.answer_context(session_id), case["type"])
            finally:
                orchestrator.reset(session_id)

            if verdict["comment"].startswith(("разбор:", "сбой")):
                failed.append(str(case["id"]))
                flag = "сбой разбора"
            else:
                group = "out_of_scope" if case["type"] == "out_of_scope" else "in-scope"
                groups[group].append(verdict)
                flag = "проверить" if verdict["faithfulness"] < 0.5 else "ok"
            print(f"[{case['id']:>2}] {flag} F={verdict['faithfulness']} "
                  f"AR={verdict['answer_relevance']} CP={verdict['context_precision']}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer}")
            print(f"     судья:  {verdict['comment']}")

    finally:
        orchestrator.close()

    for group, results in groups.items():
        print(f"{group} (N={len(results)})")
        for key in METRICS:
            if group == "out_of_scope" and key == "context_precision":
                print("context_precision: не определена")
            elif results:
                print(f"{key}: {statistics.mean(v[key] for v in results):.3f}")
            else:
                print(f"{key}: нет оценок")
    print(f"Сбоев разбора: {len(failed)} (id: {', '.join(failed) or '—'})")


if __name__ == "__main__":
    run()
