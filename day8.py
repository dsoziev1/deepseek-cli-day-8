#!/usr/bin/env python3
"""Эксперимент дня 8: как токены и стоимость растут по ходу диалога и что
ломается при переполнении контекстного окна.

Запуск:  python3 day8.py   (нужен DEEPSEEK_API_KEY в .env)

Показывает три сценария:
  1. КОРОТКИЙ диалог  — несколько реплик, токены/стоимость почти не растут.
  2. ДЛИННЫЙ диалог   — много реплик: видно, как prompt-токены (вся история
                        шлётся каждый раз) и суммарная стоимость ползут вверх.
  3. ПЕРЕПОЛНЕНИЕ     — маленькое окно:
        3a. без обрезки  → запрос ломается (ContextOverflowError);
        3b. с обрезкой   → старые реплики выкидываются, агент «забывает» их.
"""

from __future__ import annotations

import os
import tempfile

from dotenv import load_dotenv

import tokens as tok
from agent import Agent
from llm_client import LLMClient
from store import Store

load_dotenv()
# Лог JSON-обмена в этом эксперименте только мешает читать таблицы — глушим.
os.environ.setdefault("DEEPSEEK_LOG_BODIES", "0")


def _new_agent(store: Store, name: str, **kw) -> Agent:
    """Свежий пользователь+чат+агент для изолированного сценария."""
    client = LLMClient(os.environ["DEEPSEEK_API_KEY"])
    user = store.get_or_create_user(name)
    sid = store.create_session(user["id"])
    return Agent(client, store, sid, user_name=name, **kw)


def _header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    print(f"{'ход':>3} | {'prompt':>7} | {'ответ':>6} | {'итого':>6} | "
          f"{'окно%':>6} | {'$ ход':>10} | {'$ всего':>10} | реплика")
    print("-" * 72)


def run_dialog(store: Store, title: str, prompts: list[str], **kw) -> Agent:
    """Гоняет диалог, печатает по строке на ход с токенами и стоимостью."""
    agent = _new_agent(store, title, **kw)
    _header(f"{title}  (лимит окна: {agent.max_context_tokens} ток.)")
    for i, p in enumerate(prompts, 1):
        t = agent.ask(p)
        print(f"{i:>3} | {t.prompt_tokens:>7} | {t.completion_tokens:>6} | "
              f"{t.total_tokens:>6} | {t.context_pct:>5.1f}% | "
              f"{t.cost_usd:>10.6f} | {t.cumulative_cost:>10.6f} | {p[:30]}")
    print(f"\nИтог: {agent.turn_count} ходов, "
          f"∑prompt={agent.cumulative_prompt}, "
          f"∑ответ={agent.cumulative_completion}, "
          f"∑стоимость=${agent.cumulative_cost:.6f}")
    return agent


def main() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("Нет DEEPSEEK_API_KEY — впишите ключ в .env")

    db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    store = Store(db)
    print(f"(временная БД эксперимента: {db})")
    print(f"Тарифы (USD/1М): вход cache-miss=${tok.PRICE_INPUT_CACHE_MISS}, "
          f"cache-hit=${tok.PRICE_INPUT_CACHE_HIT}, выход=${tok.PRICE_OUTPUT}")

    # 1) КОРОТКИЙ диалог -------------------------------------------------
    run_dialog(store, "1) КОРОТКИЙ диалог", [
        "Привет! Назови столицу Франции одним словом.",
        "А столицу Японии?",
        "Спасибо.",
    ])

    # 2) ДЛИННЫЙ диалог --------------------------------------------------
    run_dialog(store, "2) ДЛИННЫЙ диалог", [
        "Давай придумаем фэнтези-мир. Начни с названия континента.",
        "Опиши главную реку этого континента.",
        "Какие народы там живут?",
        "Расскажи про столицу одного из народов.",
        "Какой конфликт назревает между народами?",
        "Кто главный герой истории?",
        "Чем заканчивается первая глава?",
    ])

    # 3) ПЕРЕПОЛНЕНИЕ окна ----------------------------------------------
    print("\n" + "=" * 72)
    print("3) ПЕРЕПОЛНЕНИЕ контекстного окна")
    print("=" * 72)

    # 3a — без обрезки: маленькое окно, длинная реплика → запрос ломается.
    print("\n3a) Маленькое окно (80 ток.), auto_trim=OFF — ждём поломку:")
    a = _new_agent(store, "3a-overflow", max_context_tokens=80,
                   output_reserve=20)
    long_msg = ("Запомни, пожалуйста, подробный список покупок на неделю: "
                "хлеб, молоко, яйца, сыр, масло, помидоры, огурцы, картофель, "
                "лук, морковь, курица, рис, гречка, чай, кофе, сахар, соль.")
    print(f"    оценка реплики ~{tok.estimate_tokens(long_msg)} ток., "
          f"бюджет окна {80 - 20} ток.")
    try:
        a.ask(long_msg)
        print("    (неожиданно прошло — окно оказалось больше оценки)")
    except tok.ContextOverflowError as e:
        print(f"    ✗ СЛОМАЛОСЬ как и ожидалось: {e}")

    # 3b — с обрезкой: то же окно, но auto_trim=ON → старое выкидывается.
    print("\n3b) Маленькое окно (260 ток.), auto_trim=ON — обрезаем старое:")
    b = _new_agent(store, "3b-trim", max_context_tokens=260,
                   output_reserve=60, auto_trim=True)
    secret = "Запомни кодовое слово: ОРХИДЕЯ. Просто подтверди коротко."
    print(f"    ход 1: сообщаем секрет ('{secret[:30]}…')")
    t1 = b.ask(secret)
    print(f"            prompt={t1.prompt_tokens}, обрезано={t1.trimmed}")
    fillers = [
        "Расскажи короткий факт про космос.",
        "А теперь короткий факт про океан.",
        "И ещё короткий факт про горы.",
        "Короткий факт про пустыню?",
    ]
    for i, f in enumerate(fillers, 2):
        t = b.ask(f)
        print(f"    ход {i}: '{f[:30]}' → prompt={t.prompt_tokens}, "
              f"обрезано за ход={t.trimmed}")
    final = b.ask("Какое кодовое слово я просил запомнить в самом начале?")
    print(f"    ход {len(fillers)+2}: спрашиваем секрет → обрезано={final.trimmed}")
    print(f"            ОТВЕТ АГЕНТА: {final.reply[:120]}")
    remembered = "ОРХИДЕЯ" in final.reply.upper()
    print("    → " + ("агент ВСПОМНИЛ секрет (окно ещё вмещало его)"
                      if remembered else
                      "агент ЗАБЫЛ секрет: ранние реплики вытеснены из окна "
                      "обрезкой — прямое следствие лимита токенов."))

    store.close()
    os.remove(db)
    print("\nГотово. Видно: prompt-токены и стоимость растут с длиной истории; "
          "при переполнении окна запрос либо падает, либо теряет старый контекст.")


if __name__ == "__main__":
    main()
