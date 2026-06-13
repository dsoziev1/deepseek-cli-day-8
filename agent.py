#!/usr/bin/env python3
"""Слой 2 — Agent: диалог с УЧЁТОМ ТОКЕНОВ (День 8).

Наследует day7 (persistent история в SQLite) и добавляет работу с токенами:
  • перед отправкой ОЦЕНИВАЕТ размер запроса (вся история) в токенах;
  • ловит ПЕРЕПОЛНЕНИЕ контекстного окна ДО обращения к API
    (ContextOverflowError) либо, в режиме auto_trim, обрезает старые реплики;
  • после ответа берёт ТОЧНЫЙ usage из ответа DeepSeek и считает стоимость;
  • копит суммарные токены/стоимость за время жизни агента.

Так наглядно видно, как по мере диалога растут токены запроса (история шлётся
целиком каждый раз), растёт стоимость, и что именно ломается при переполнении.

Источник правды для истории — по-прежнему SQLite (day7). В контекст модели,
однако, может уйти ОБРЕЗАННАЯ версия истории (auto_trim) — и тогда агент
«забывает» самые старые реплики: прямое следствие лимита токенов.
"""

from __future__ import annotations

from dataclasses import dataclass

import tokens as tok
from llm_client import LLMClient
from store import Store

DEFAULT_SYSTEM_PROMPT = (
    "Ты дружелюбный и эрудированный ассистент. Отвечай развёрнуто и полно: "
    "раскрывай тему обстоятельно, давай контекст, детали, примеры и, где "
    "уместно, структурируй ответ по пунктам или абзацам. Не ограничивайся "
    "одной фразой — стремись к исчерпывающему, но связному ответу. "
    "Помни контекст предыдущих сообщений в диалоге."
)


def build_system_prompt(user_name: str | None) -> str:
    """Системный промпт с учётом имени пользователя (идентификация day7)."""
    base = DEFAULT_SYSTEM_PROMPT
    if user_name:
        base += f" Твоего собеседника зовут {user_name}; обращайся к нему по имени."
    return base


@dataclass
class TurnResult:
    """Итог одного хода: ответ + токены/стоимость (точные и накопленные)."""

    reply: str
    # оценка токенов ТЕКУЩЕГО сообщения пользователя (только новая реплика)
    message_tokens: int
    # точные токены этого обмена (из usage ответа DeepSeek)
    prompt_tokens: int          # = ВСЯ история диалога, ушедшая в запрос
    completion_tokens: int      # = ответ модели
    total_tokens: int
    cost_usd: float             # полная стоимость хода
    cost_prompt: float          # стоимость запроса (входа)
    cost_completion: float      # стоимость ответа (выхода)
    # локальная оценка запроса (всей истории) ДО отправки — для сравнения с фактом
    estimate_prompt: int
    # сколько старых реплик обрезано (auto_trim), 0 если не обрезали
    trimmed: int
    # заполнение контекстного окна
    context_limit: int
    context_used: int           # = prompt_tokens
    context_pct: float
    # накопительно за время жизни агента (сбрасывается при рестарте процесса)
    cumulative_prompt: int
    cumulative_completion: int
    cumulative_cost: float


class Agent:
    """Stateful-агент с персистентной историей и учётом токенов."""

    def __init__(
        self,
        client: LLMClient,
        store: Store,
        session_id: str,
        user_name: str | None = None,
        system_prompt: str | None = None,
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        max_context_tokens: int | None = None,
        output_reserve: int = tok.DEFAULT_OUTPUT_RESERVE,
        auto_trim: bool = False,
    ) -> None:
        self._client = client
        self._store = store
        self.session_id = session_id
        self.model = model
        self.temperature = temperature
        self.system_prompt = system_prompt or build_system_prompt(user_name)
        # Лимит контекста: по модели, либо переопределённый (удобно для демо
        # переполнения — можно поставить маленький).
        self.max_context_tokens = max_context_tokens or tok.context_limit(model)
        # Базовый (запрошенный) резерв; фактический пересчитываем под окно.
        self._base_reserve = output_reserve
        self.output_reserve = self._fit_reserve()
        self.auto_trim = auto_trim
        # ВОССТАНОВЛЕНИЕ КОНТЕКСТА (day7): грузим прошлые реплики из БД.
        history = store.load_messages(session_id)
        self.messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            *history,
        ]
        # Накопительные счётчики токенов/стоимости за жизнь этого экземпляра.
        self.cumulative_prompt = 0
        self.cumulative_completion = 0
        self.cumulative_cost = 0.0

    def _fit_reserve(self) -> int:
        """Резерв под ответ не больше половины окна — иначе маленькое демо-окно
        (напр. 200) переполнялось бы даже на первой реплике."""
        return min(self._base_reserve, self.max_context_tokens // 2)

    def set_limits(
        self,
        max_context_tokens: int | None = None,
        auto_trim: bool | None = None,
    ) -> None:
        """Меняет лимит окна / режим обрезки на лету (управление из UI)."""
        if max_context_tokens is not None:
            self.max_context_tokens = max_context_tokens
            self.output_reserve = self._fit_reserve()
        if auto_trim is not None:
            self.auto_trim = auto_trim

    def model_limit(self) -> int:
        """Штатный лимит контекстного окна модели (для опции «лимит модели»)."""
        return tok.context_limit(self.model)

    # --- токены текущего состояния --------------------------------------

    @property
    def context_tokens(self) -> int:
        """Оценка токенов всей текущей истории (что уйдёт в следующий запрос)."""
        return tok.estimate_messages_tokens(self.messages)

    @property
    def context_pct(self) -> float:
        """Насколько заполнено контекстное окно (по оценке), %."""
        return 100.0 * self.context_tokens / self.max_context_tokens

    def _fit_payload(self, candidate: list[dict]) -> tuple[list[dict], int]:
        """Готовит payload под лимит: либо как есть, либо обрезает старые реплики.

        Возвращает (payload, trimmed). Если не помещается и auto_trim выключен —
        бросает ContextOverflowError (показываем, что ломается).
        """
        budget = self.max_context_tokens - self.output_reserve
        needed = tok.estimate_messages_tokens(candidate)
        if needed <= budget:
            return candidate, 0
        if not self.auto_trim:
            raise tok.ContextOverflowError(
                needed, self.max_context_tokens, self.output_reserve
            )
        # auto_trim: держим system (0) и срезаем самые старые реплики, пока
        # не влезем. Последнюю (свежую) реплику пользователя не трогаем.
        system, rest = candidate[:1], candidate[1:]
        trimmed = 0
        while len(rest) > 1 and tok.estimate_messages_tokens(system + rest) > budget:
            rest.pop(0)
            trimmed += 1
        payload = system + rest
        if tok.estimate_messages_tokens(payload) > budget:
            # даже system + одна реплика не влезли — это уже не починить обрезкой.
            raise tok.ContextOverflowError(
                tok.estimate_messages_tokens(payload),
                self.max_context_tokens,
                self.output_reserve,
            )
        return payload, trimmed

    def ask(self, text: str) -> TurnResult:
        """Ход диалога с подсчётом токенов и защитой от переполнения."""
        # Кандидат на отправку = вся история + новая реплика пользователя.
        candidate = self.messages + [{"role": "user", "content": text}]
        message_tokens = tok.estimate_tokens(text)       # только новая реплика
        estimate_prompt = tok.estimate_messages_tokens(candidate)  # вся история
        # ПРЕДПОЛЁТНАЯ ПРОВЕРКА: влезаем ли в окно. Может бросить overflow
        # ДО любых изменений состояния и до сетевого запроса.
        payload, trimmed = self._fit_payload(candidate)

        # Прошли проверку — фиксируем реплику пользователя (память + БД).
        self.messages.append({"role": "user", "content": text})
        self._store.append_message(self.session_id, "user", text)

        # Запрос к LLM (payload может быть обрезанной версией истории).
        result = self._client.chat(
            payload, model=self.model, temperature=self.temperature
        )
        reply = result.content

        # Ответ ассистента — в память и БД.
        self.messages.append({"role": "assistant", "content": reply})
        self._store.append_message(self.session_id, "assistant", reply)

        # ТОЧНЫЙ учёт токенов из ответа DeepSeek + стоимость (вход/выход).
        usage = tok.Usage.from_api(result.usage)
        cost_prompt = usage.input_cost_usd()
        cost_completion = usage.output_cost_usd()
        cost = cost_prompt + cost_completion
        self.cumulative_prompt += usage.prompt_tokens
        self.cumulative_completion += usage.completion_tokens
        self.cumulative_cost += cost

        return TurnResult(
            reply=reply,
            message_tokens=message_tokens,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=cost,
            cost_prompt=cost_prompt,
            cost_completion=cost_completion,
            estimate_prompt=estimate_prompt,
            trimmed=trimmed,
            context_limit=self.max_context_tokens,
            context_used=usage.prompt_tokens,
            context_pct=100.0 * usage.prompt_tokens / self.max_context_tokens,
            cumulative_prompt=self.cumulative_prompt,
            cumulative_completion=self.cumulative_completion,
            cumulative_cost=self.cumulative_cost,
        )

    @property
    def turn_count(self) -> int:
        """Сколько реплик пользователя было в диалоге (для логов/отладки)."""
        return sum(1 for m in self.messages if m["role"] == "user")
