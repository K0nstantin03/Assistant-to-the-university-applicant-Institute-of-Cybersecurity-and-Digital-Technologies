"""
orchestrator.py — ядро системы: конечный автомат, переключающий роли агентов.

ПРАКТИКА 3. Что делает студент:
  1. описать роли в ROLES — минимум две, с разными зонами ответственности
  2. заполнить INTENT_TO_ROLE и TRANSITIONS — граф переходов автомата
  3. реализовать detect_intent() — определение интента пользователя

Готово и трогать не нужно: route(), handle(), подключение MCP и LLM.

Критерии приёмки:
  - ролей не меньше двух, у каждой описана своя зона ответственности
  - граф переходов задан структурой данных, а не цепочкой if по всему файлу
  - смена интента в диалоге переключает роль, это видно в логе
  - неизвестный интент не роняет процесс, а уходит в состояние по умолчанию
  - контекст при переходе не теряется: вторая роль видит найденное первой
  - вызов инструмента идёт через MCP-клиент, а не прямым импортом функции поиска

НЕ МЕНЯТЬ: сигнатуру handle(session_id, text) -> str. Это единственная точка
входа в систему, и её вызывают оба канала (app.py, vk_bot.py) и test_suite.py.

Порядок сдачи. На П3 сквозного ответа ещё не будет: build_messages() и клиент LLM
пишутся на П4. Проверяйте автомат отдельно — вызовом detect_intent() и route()
на наборе фраз. Сквозной ответ появится на П4, память подключится на П5.
"""

import logging
import re
import guardrails
import memory
import prompts
from contracts import Chunk
from llm_client import build_client
from mcp_client import MCPTools

log = logging.getLogger(__name__)

BLOCKED_REPLY = "Запрос отклонён слоем безопасности. Переформулируйте вопрос по существу темы."


class Orchestrator:

    """Оркестратор ролей ассистента абитуриента."""

    # --- Роли: у каждой своя зона ответственности ---

    ROLES: dict[str, dict] = {

        "analyst": {

            "description": (

                "отвечает на общие вопросы приёма: правила, сроки "

                "подачи документов, перечень документов, направления "

                "подготовки, заявления и проходные баллы прошлых лет. "

                "Не консультирует по общежитию, стоимости обучения и "

                "вступительным испытаниям — для этого есть отдельные "

                "роли. Меняет исход, когда вопрос относится к общим "

                "правилам приёма или когда интент не распознан и нужна "

                "роль по умолчанию."

            ),

            "temperature": 0.2,

            "filters": {"category": "admission"},

        },

        "dormitory": {

            "description": (

                "отвечает на вопросы об общежитии: условия заселения, "

                "документы для заселения, предоставление мест и правила "

                "проживания. Не консультирует по стоимости обучения, "

                "экзаменам и общим правилам приёма; не переключается "

                "напрямую в другую специализированную роль — сначала "

                "возвращается в analyst. Меняет исход, когда вопрос "

                "касается общежития: вместо общих правил приёма "

                "подставляет фрагменты рубрики dormitory."

            ),

            "temperature": 0.2,

            "filters": {"category": "dormitory"},

        },

        "cost": {

            "description": (

                "отвечает на вопросы о стоимости обучения: цена, "

                "оплата, рассрочка, договор и приказы об установлении "

                "стоимости. Не консультирует по общежитию, экзаменам и "

                "общим правилам приёма; не переключается напрямую в "

                "другую специализированную роль — сначала возвращается "

                "в analyst. Меняет исход, когда вопрос касается оплаты: "

                "вместо общих правил приёма подставляет фрагменты "

                "рубрики cost."

            ),

            "temperature": 0.2,

            "filters": {"category": "cost"},

        },

        "exams": {

            "description": (

                "отвечает на вопросы о вступительных испытаниях: "

                "экзамены, предметы ЕГЭ, минимальные баллы, "

                "дополнительные испытания и требования для поступления. "

                "Не консультирует по общежитию, стоимости обучения и "

                "общим правилам приёма; не переключается напрямую в "

                "другую специализированную роль — сначала возвращается "

                "в analyst. Меняет исход, когда вопрос касается "

                "экзаменов: вместо общих правил приёма подставляет "

                "фрагменты рубрики exams."

            ),

            "temperature": 0.2,

            "filters": {"category": "exams"},

        },

    }

    INITIAL_ROLE = "analyst"

    FALLBACK_ROLE = "analyst"

    # --- Граф переходов конечного автомата ---

    # analyst — общая роль и хаб: из неё можно перейти в любую рубрику.
    # Специализированные роли возвращаются только в analyst или остаются
    # в своей рубрике. Прямые переходы между ними запрещены: иначе роль
    # молча меняет предметную область без общего контекста.
    TRANSITIONS: dict[str, set[str]] = {

        "analyst": {"analyst", "dormitory", "cost", "exams"},

        "dormitory": {"analyst", "dormitory"},

        "cost": {"analyst", "cost"},

        "exams": {"analyst", "exams"},

    }

    # --- Соответствие интентов ролям ---

    # Ключи интентов намеренно отличаются от названий ролей: интент — это
    # то, чего хочет пользователь, а роль — внутренний исполнитель.
    INTENT_TO_ROLE: dict[str, str] = {

        "admission": "analyst",

        "housing": "dormitory",

        "tuition": "cost",

        "entrance_exams": "exams",

        "unknown": "analyst",

    }

    def __init__(self):

        self.tools = MCPTools()

        self.llm = build_client()

        memory.create_schema()

        self._state: dict[str, str] = {}

        self._context: dict[str, list[Chunk]] = {}

        self.usage: list[dict] = []

    # --- Определение интента пользователя ---

    def detect_intent(self, text: str) -> str:

        """Определить категорию вопроса абитуриента.

        Возвращает ключ из INTENT_TO_ROLE.

        При неизвестном запросе возвращает unknown.

        """

        text_lower = text.lower().strip().replace("ё", "е")

        if not text_lower:

            return "unknown"

        # 1. Вопросы об общежитии

        dormitory_patterns = [

            r"\bобщежити\w*",

            r"\bзаселени\w*",

            r"\bпроживани\w*",

            r"\bпоселиться\b",

            r"\bкомендант\w*",

            r"\bместо в общежитии\b",

            r"\bдокумент\w* для заселени\w*",

            r"\bоплат\w* за проживани\w*",

        ]

        if any(

            re.search(pattern, text_lower)

            for pattern in dormitory_patterns

        ):

            return "housing"

        admission_deadline_patterns = [

            r"\bподать\s+документ\w*",

            r"\bподач\w*\s+документ\w*",

            r"\bприем\w*\s+документ\w*",

            r"\bсрок\w*\s+подач\w*",

            r"\bдо\s+какого\s+числа\b",

            r"\bзавершени\w*\s+прием\w*\s+документ\w*",

            r"\bзаявлени\w*\s+о\s+прием\w*",

        ]

        if any(

            re.search(pattern, text_lower)

            for pattern in admission_deadline_patterns

        ):

            return "admission"

        # 2. Вопросы о стоимости обучения

        cost_patterns = [

            r"\bстоимост\w*",

            r"\bстоить\b",

            r"\bсколько стоит\b",

            r"\bцен\w* на обучени\w*",

            r"\bплатн\w* (?:обучени|отделени|мест)\w*",

            r"\bоплат\w* за обучени\w*",

            r"\bоплат\w* обучени\w*",

            r"\bконтракт\w*",

            r"\bдоговорн\w* основ\w*",

            r"\bрассрочк\w*",

            r"\bприказ\w* о стоимост\w*",

        ]

        if any(

            re.search(pattern, text_lower)

            for pattern in cost_patterns

        ):

            return "tuition"

        # 3. Вопросы о вступительных испытаниях

        exams_patterns = [

            r"\bегэ\b",

            r"\bвступительн\w* экзамен\w*",

            r"\bвступительн\w* испытани\w*",

            r"\bэкзамен\w*",

            r"\bминимальн\w* балл\w*",

            r"\bпредмет\w* для поступлени\w*",

            r"\bкакие предметы\b",

            r"\bрезультат\w* экзамен\w*",

            r"\bдополнительн\w* испытани\w*",

            r"\bперечень испытани\w*",

        ]

        if any(

            re.search(pattern, text_lower)

            for pattern in exams_patterns

        ):

            return "entrance_exams"

        # 4. Вопросы о приёме в вуз

        admission_patterns = [

            r"\bпоступлени\w*",

            r"\bприем\w*",

            r"\bабитуриент\w*",

            r"\bподать заявлени\w*",

            r"\bподач\w* документ\w*",

            r"\bдокумент\w* для поступлени\w*",

            r"\bсрок\w* подач\w*",

            r"\bдо какого числа\b",

            r"\bна бюджет\b",

            r"\bнаправлени\w* подготовк\w*",

            r"\bспециальност\w*",

            r"\bпроходн\w* балл\w* прошл\w* лет\b",

            r"\bцелев\w* обучени\w*",

            r"\bконкурсн\w* списк\w*",

            r"\bприемн\w* комисси\w*",

            r"\bдва направлени\w*",

            r"\bнесколько направлени\w*",

            r"\bправил\w* приема\b",

            r"\bсрок\w* приема\b",

            r"\bзаявлени\w* на бюджет\b",

        ]

        if any(

            re.search(pattern, text_lower)

            for pattern in admission_patterns

        ):

            return "admission"

        # 5. Неизвестный интент.
        # Нельзя считать любой вопрос вопросом о приёме: тогда «Кто такой ден?»
        # уходит в admission, и состояние по умолчанию недостижимо.
        return "unknown"

    # --- Готовая механика: не менять ---

    def route(self, session_id: str, intent: str) -> str:

        """Перевести автомат в новое состояние и вернуть активную роль."""

        current = self._state.get(session_id, self.INITIAL_ROLE)

        target = self.INTENT_TO_ROLE.get(intent, self.FALLBACK_ROLE)

        allowed = self.TRANSITIONS.get(current, {self.FALLBACK_ROLE})

        rolled_back = target not in allowed

        if rolled_back:

            log.warning(

                "Переход %s -> %s запрещён, откат в %s",

                current,

                target,

                self.FALLBACK_ROLE,

            )

            target = self.FALLBACK_ROLE

        if target != current:

            log.info(

                "Сессия %s: роль %s -> %s (интент %s%s)",

                session_id,

                current,

                target,

                intent,

                ", откат" if rolled_back else "",

            )

        self._state[session_id] = target

        return target

    @staticmethod
    def search_phrases(question: str) -> list[str]:
        """Сопоставить разговорные выражения с терминологией документов."""
        text = question.lower()
        phrases = []
        if re.search(r"вуз|университет|высш\w* учебн", text) and re.search(
            r"сколько|количеств|одновременно|максимум|сразу|лимит", text
        ):
            phrases.append("организаций высшего образования")
        if "бюджет" in text and re.search(r"платн|контракт|договор", text):
            phrases.extend(["от зачисления на бюджетные места", "первом семестре",
                            "одно заявление на места"])
        if re.search(r"дистанцион|удален|удалён|онлайн", text) and re.search(
            r"испытани|экзамен", text
        ):
            if re.search(r"общежити|проживани|заселени", text):
                phrases.append("дистанционных технологий общежитие")
        return phrases

    def handle(self, session_id: str, text: str) -> str:

        """Единственная точка входа.

        Конвейер: guardrail -> память -> интент -> роль ->

        поиск через MCP -> сборка промпта -> LLM -> память -> ответ.

        """

        text = text.strip()
        if not text:
            return "Пришлите вопрос текстом."

        verdict = guardrails.check(text)

        if not verdict.allowed:

            guardrails.log_attempt(session_id, text, verdict)

            log.warning(

                "Сессия %s: запрос заблокирован (%s)",

                session_id,

                verdict.reason,

            )

            return BLOCKED_REPLY

        recall = re.fullmatch(
            r"(?:напомни[, ]+)?(?:какой (?:был )?мой|повтори мой) "
            r"(первый|предыдущий|последний) вопрос[?!. ]*", text, re.IGNORECASE,
        )
        if recall:
            prior = memory.user_question(session_id, first=recall[1].lower() == "первый")
            answer = f"Вы спрашивали: «{prior}»" if prior else "В этой сессии ещё нет предыдущих вопросов."
            self._context.pop(session_id, None)
            memory.save(session_id, "user", text)
            memory.save(session_id, "assistant", answer)
            return answer

        previous_role = self._state.get(session_id, self.INITIAL_ROLE)

        intent = self.detect_intent(text)

        role = self.route(session_id, intent)

        role_config = self.ROLES[role]

        filters = role_config.get("filters") or {}

        if filters:

            chunks = self.tools.search_filtered(text, filters)

        else:

            chunks = self.tools.search(text)

        phrases = self.search_phrases(text)
        if phrases:
            passages = self.tools.search_passages(text, phrases)
            exam_period = re.search(r"(?:на|во) время|на (?:дни|период)|в дни", text.lower())
            if role == "dormitory" and exam_period and "после" not in text.lower():
                during = [c for c in passages if "после завершения" not in c.text.lower()]
                if during:
                    passages = during
            # Для вопроса о проживании во время онлайн-экзамена точное
            # совпадение обеих тем исключает правила о других периодах.
            candidates = passages if passages and role == "dormitory" else passages + chunks
            unique = {(c.source, c.page, c.text): c for c in candidates}
            chunks = list(unique.values())[:6]

        # Контекст переезжает между ролями.

        # Новая роль видит результаты предыдущего поиска.

        if role != previous_role:

            known = {

                (c.source, c.page, c.text[:80])

                for c in chunks

            }

            chunks = chunks + [

                c

                for c in self._context.get(session_id, [])

                if (c.source, c.page, c.text[:80]) not in known

            ]

        self._context[session_id] = chunks

        history = memory.window(session_id)

        memory.save(session_id, "user", text)

        messages = prompts.build_messages(

            role,

            text,

            chunks,

            history,

        )

        if phrases and passages:
            # Ответ строится по найденным положениям. Примеры диалогов
            # в ролевом промпте могут отвлечь небольшую модель от этих цитат.
            messages[0]["content"] = (
                "Ответь абитуриенту по-русски по приведённым выдержкам из правил. "
                "Сначала дай прямой ответ на вопрос, затем кратко объясни условия. "
                "К каждому выводу добавь [файл, стр. N] из соответствующей выдержки. "
                "Проверь, к чему относится каждое число и на какой период действует правило. "
                "Если сведения о запрошенном факте отсутствуют, прямо скажи об этом."
            )

        prompt_size = self.llm.count_tokens(

            "\n".join(m["content"] for m in messages)

        )

        log.info(

            "Сессия %s: роль %s, чанков %d, промпт ~%d токенов",

            session_id,

            role,

            len(chunks),

            prompt_size,

        )

        answer = self.llm.generate(

            messages,

            temperature=role_config["temperature"],

        )

        self.usage.append({

            "session_id": session_id,

            "role": role,

            "prompt_tokens": prompt_size,

            "completion_tokens": self.llm.count_tokens(answer),

        })

        memory.save(session_id, "assistant", answer)

        return answer

    def answer_context(self, session_id: str) -> list[Chunk]:
        """Фрагменты, использованные для последнего ответа сессии."""
        return self._context.get(session_id, []).copy()

    def reset(self, session_id: str) -> None:

        """Сбросить сессию: состояние автомата, контекст и историю."""

        self._state.pop(session_id, None)

        self._context.pop(session_id, None)

        memory.clear(session_id)

    def close(self) -> None:

        """Закрыть MCP-клиент."""

        self.tools.close()
