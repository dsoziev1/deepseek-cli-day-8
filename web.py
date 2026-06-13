#!/usr/bin/env python3
"""Слой 3 — веб (FastAPI): идентификация + персистентные диалоги (День 7).

Что нового по сравнению с day6:
  • простая идентификация пользователя — ввод имени (POST /login);
  • идентификация чата (сессии) — UUID, привязанный к пользователю;
  • история диалога хранится в SQLite (слой Store), а не только в памяти,
    поэтому переживает перезапуск приложения.

Память процесса (_agents) теперь лишь КЭШ живых Agent. Источник правды —
SQLite. Если после рестарта нужного Agent нет в кэше, он пересобирается из
БД (с восстановлением всей истории) — диалог продолжается бесшовно.

Эндпоинты:
  GET    /                          — HTML: ввод имени → список чатов → диалог;
  POST   /login    {name}           — найти/создать пользователя, отдать его чаты;
  POST   /session  {user_id}        — создать новый чат, вернуть session_id;
  GET    /session/{id}/messages     — история чата (для восстановления на экране);
  POST   /chat     {session_id, message} -> {session_id, reply};
  DELETE /session/{id}              — удалить чат вместе с историей.

Запуск:  uvicorn web:app --reload   →   http://127.0.0.1:8000
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import tokens as tok
from agent import Agent
from llm_client import LLMClient, LLMError
from store import Store

load_dotenv()

app = FastAPI(title="DeepSeek persistent agent — День 7")

# Один транспорт и одно хранилище на процесс; инъектируются в каждый Agent (DI).
_llm_client: LLMClient | None = None
_store: Store | None = None

# КЭШ живых Agent в памяти процесса: {session_id: Agent}. Это НЕ источник
# правды — при рестарте кэш пуст, и Agent пересобирается из SQLite.
_agents: dict[str, Agent] = {}


class LoginRequest(BaseModel):
    name: str


class NewSessionRequest(BaseModel):
    user_id: int


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ConfigRequest(BaseModel):
    # null или 0 → использовать штатный лимит модели
    max_context: int | None = None
    auto_trim: bool = False


@app.on_event("startup")
def _startup() -> None:
    global _llm_client, _store
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    db_path = os.environ.get("DEEPSEEK_DB", "day8.db")
    _llm_client = LLMClient(api_key)  # LLMError при пустом ключе всплывёт тут
    _store = Store(db_path)
    app.state.model = model
    # Параметры токенов (day8). DEEPSEEK_MAX_CONTEXT удобно поставить маленьким,
    # чтобы вживую увидеть переполнение; DEEPSEEK_AUTO_TRIM=1 включает обрезку.
    mc = os.environ.get("DEEPSEEK_MAX_CONTEXT")
    app.state.max_context = int(mc) if mc else None
    app.state.auto_trim = os.environ.get("DEEPSEEK_AUTO_TRIM", "0") != "0"
    limit = app.state.max_context or tok.context_limit(model)
    log_on = os.environ.get("DEEPSEEK_LOG_BODIES", "1") != "0"
    print(
        f"[startup] модель: {model}; ключ задан: {bool(api_key)}; БД: {db_path}; "
        f"стартовый лимит контекста: {limit}; auto_trim: {app.state.auto_trim}; "
        f"лог JSON API в консоль: {'ВКЛ' if log_on else 'выкл'}",
        flush=True,
    )
    print(
        "[startup] лимит и обрезку можно менять прямо в веб-интерфейсе "
        "(панель над чатом).",
        flush=True,
    )


def _get_agent(session_id: str) -> Agent:
    """Возвращает живой Agent из кэша или ПЕРЕСОБИРАЕТ его из SQLite.

    Именно здесь происходит восстановление контекста после перезапуска:
    конструктор Agent грузит всю историю чата из Store.
    """
    agent = _agents.get(session_id)
    if agent is not None:
        return agent
    owner_id = _store.session_owner(session_id)
    if owner_id is None:
        raise KeyError(session_id)
    user = _store.get_user(owner_id)
    agent = Agent(
        _llm_client,
        _store,
        session_id,
        user_name=user["name"] if user else None,
        model=app.state.model,
        max_context_tokens=app.state.max_context,
        auto_trim=app.state.auto_trim,
    )
    _agents[session_id] = agent
    print(
        f"[restore] чат {session_id} восстановлен из БД "
        f"({len(agent.messages) - 1} реплик)",
        flush=True,
    )
    return agent


@app.post("/login")
async def login(req: LoginRequest):
    """Идентификация по имени: находит/создаёт пользователя и его чаты."""
    name = req.name.strip()
    if not name:
        return JSONResponse(status_code=400, content={"error": "Введите имя."})
    user = _store.get_or_create_user(name)
    sessions = _store.list_sessions(user["id"])
    print(f"[login] {name} (id={user['id']}), чатов: {len(sessions)}", flush=True)
    return {"user": user, "sessions": sessions}


@app.post("/session")
async def new_session(req: NewSessionRequest):
    """Создаёт новый чат для пользователя."""
    if _store.get_user(req.user_id) is None:
        return JSONResponse(
            status_code=404, content={"error": "Пользователь не найден."}
        )
    session_id = _store.create_session(req.user_id)
    print(f"[session] новый чат {session_id} для user={req.user_id}", flush=True)
    return {"session_id": session_id}


@app.get("/session/{session_id}/messages")
async def get_messages(session_id: str):
    """История чата для восстановления на экране (без системной реплики)."""
    if _store.session_owner(session_id) is None:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    return {"session_id": session_id, "messages": _store.load_messages(session_id)}


def _config_payload(agent: Agent) -> dict:
    """Текущие настройки лимита/обрезки чата — для UI."""
    model_limit = agent.model_limit()
    return {
        "max_context": agent.max_context_tokens,
        "auto_trim": agent.auto_trim,
        "output_reserve": agent.output_reserve,
        "model_limit": model_limit,
        "use_model_limit": agent.max_context_tokens == model_limit,
    }


@app.get("/session/{session_id}/config")
async def get_config(session_id: str):
    """Текущий лимит окна и режим обрезки для чата."""
    try:
        agent = _get_agent(session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    return _config_payload(agent)


@app.post("/session/{session_id}/config")
async def set_config(session_id: str, req: ConfigRequest):
    """Меняет лимит контекста (или ставит лимит модели) и режим обрезки.

    Управляется прямо из веб-интерфейса: так можно вживую упереться в лимит и
    увидеть переполнение, не перезапуская сервер.
    """
    try:
        agent = _get_agent(session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    # max_context пустой/0 → штатный лимит модели.
    limit = req.max_context if req.max_context else agent.model_limit()
    agent.set_limits(max_context_tokens=limit, auto_trim=req.auto_trim)
    print(
        f"[config] {session_id}: лимит={agent.max_context_tokens} "
        f"(модель={agent.model_limit()}), auto_trim={agent.auto_trim}",
        flush=True,
    )
    return _config_payload(agent)


@app.post("/chat")
async def chat(req: ChatRequest):
    """Основной эндпоинт. Достаёт/восстанавливает Agent и зовёт ask()."""
    message = req.message.strip()
    if not message:
        return JSONResponse(status_code=400, content={"error": "Пустое сообщение."})
    try:
        agent = _get_agent(req.session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})

    try:
        # ask() — блокирующий httpx + запись в SQLite: уводим в threadpool,
        # чтобы не подвешивать event loop FastAPI.
        t = await run_in_threadpool(agent.ask, message)
    except tok.ContextOverflowError as e:
        # ПЕРЕПОЛНЕНИЕ контекста поймано ДО запроса к API — показываем числа.
        print(f"[overflow] {req.session_id}: {e}", flush=True)
        return JSONResponse(
            status_code=413,
            content={
                "error": str(e),
                "overflow": True,
                "needed": e.needed,
                "limit": e.limit,
                "reserve": e.reserve,
            },
        )
    except LLMError as e:
        return JSONResponse(status_code=502, content={"error": str(e)})

    print(
        f"[chat] {req.session_id} ход #{agent.turn_count}: "
        f"prompt={t.prompt_tokens} compl={t.completion_tokens} "
        f"({t.context_pct:.1f}% окна) "
        f"стоимость хода=${t.cost_usd:.6f} (запрос ${t.cost_prompt:.6f} + "
        f"ответ ${t.cost_completion:.6f}) всего=${t.cumulative_cost:.6f} "
        f"trim={t.trimmed} :: {message[:40]!r} -> {t.reply[:40]!r}",
        flush=True,
    )
    return {
        "session_id": req.session_id,
        "reply": t.reply,
        "tokens": {
            "message": t.message_tokens,
            "prompt": t.prompt_tokens,
            "completion": t.completion_tokens,
            "total": t.total_tokens,
            "estimate_prompt": t.estimate_prompt,
            "trimmed": t.trimmed,
            "context_limit": t.context_limit,
            "context_used": t.context_used,
            "context_pct": round(t.context_pct, 2),
        },
        "cost": {
            "turn_usd": t.cost_usd,
            "turn_prompt_usd": t.cost_prompt,
            "turn_completion_usd": t.cost_completion,
            "cumulative_usd": t.cumulative_cost,
            "cumulative_prompt": t.cumulative_prompt,
            "cumulative_completion": t.cumulative_completion,
        },
    }


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Удаляет чат и его историю из БД и из кэша."""
    _agents.pop(session_id, None)
    deleted = _store.delete_session(session_id)
    return {"deleted": deleted, "session_id": session_id}


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return PAGE


PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepSeek — День 8: работа с токенами</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 820px; margin: 22px auto;
         padding: 0 16px; background: #0f1117; color: #e6e6e6; }
  h1 { font-size: 1.25rem; }
  .hint { color: #8a8f98; font-size: .82rem; }
  .card { border: 1px solid #2a2d38; border-radius: 8px; padding: 14px;
          background: #1a1d27; margin: 12px 0; }
  #log { min-height: 280px; }
  .msg { margin: 8px 0; padding: 8px 12px; border-radius: 8px; white-space: pre-wrap;
         word-wrap: break-word; line-height: 1.45; }
  .user { background: #20304d; }
  .bot  { background: #1f2630; }
  .err  { background: #3a1f24; color: #ff9b9b; }
  .role { font-size: .72rem; color: #8a8f98; display: block; margin-bottom: 2px; }
  .row { display: flex; gap: 8px; }
  input { flex: 1; padding: 10px; font-size: 1rem; border-radius: 8px;
          border: 1px solid #333; background: #1a1d27; color: #e6e6e6; }
  button { padding: 10px 16px; font-size: .95rem; border: 0; border-radius: 8px;
           background: #4f7cff; color: #fff; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  button.sec { background: #3a3f4b; }
  .sess { display: flex; justify-content: space-between; align-items: center;
          gap: 8px; padding: 8px 10px; border: 1px solid #2a2d38; border-radius: 8px;
          margin: 6px 0; cursor: pointer; background: #161922; }
  .sess:hover { border-color: #4f7cff; }
  .sess .meta { font-size: .74rem; color: #8a8f98; white-space: nowrap; }
  .pill { font-size: .72rem; background: #20304d; padding: 2px 8px; border-radius: 99px; }
  .hidden { display: none; }
  #who { font-weight: 600; }
  .tokmeta { font-size: .7rem; color: #8a8f98; margin: -2px 0 8px 4px; }
  .tokmeta b { color: #b9c2d0; }
  .trim { color: #ffcf8b; }
  #stats { display: flex; flex-wrap: wrap; gap: 10px 18px; font-size: .78rem;
           color: #c7ccd4; padding: 8px 12px; }
  #stats .k { color: #8a8f98; }
  .bar { height: 8px; border-radius: 99px; background: #2a2d38; overflow: hidden;
         flex: 1 1 160px; min-width: 120px; align-self: center; }
  .bar > i { display: block; height: 100%; background: #4f7cff; width: 0; }
  .bar.warn > i { background: #e0a23b; }
  .bar.over > i { background: #d9534f; }
</style>
</head>
<body>
  <h1>День 8 — работа с токенами (DeepSeek)</h1>
  <p class="hint">Под каждым ответом — точные токены из usage DeepSeek и
    стоимость хода. История шлётся целиком каждый раз, поэтому prompt-токены и
    стоимость растут с каждым ходом. При переполнении окна запрос ломается
    (или обрезается). Чаты и история хранятся в SQLite и остаются доступны
    после перезапуска: имя запоминается в браузере, вкладка сама возвращает
    к вашим чатам.</p>

  <!-- Экран 1: вход по имени -->
  <div id="loginCard" class="card">
    <div class="row">
      <input id="name" placeholder="Ваше имя…" autocomplete="off">
      <button onclick="login()">Войти</button>
    </div>
  </div>

  <!-- Экран 2: список чатов -->
  <div id="sessionsCard" class="card hidden">
    <p>Привет, <span id="who"></span>! Ваши чаты:</p>
    <div id="sessions"></div>
    <div class="row" style="margin-top:10px">
      <button onclick="newChat()">+ Новый чат</button>
      <button class="sec" onclick="logout()">Сменить пользователя</button>
    </div>
  </div>

  <!-- Экран 3: диалог -->
  <div id="chatCard" class="card hidden">
    <p class="hint">Чат: <span id="sid"></span></p>

    <!-- Управление лимитом контекста прямо из UI (day8) -->
    <div id="cfg" class="card">
      <label><input type="checkbox" id="useModel" checked onchange="onLimitMode()">
        лимит модели (<b id="modelLimit">?</b> ток.)</label>
      <span style="margin:0 6px">или свой:</span>
      <input id="limitInput" type="number" min="50" step="50" value="200"
             style="max-width:120px" disabled>
      <label style="margin-left:10px"><input type="checkbox" id="autoTrim"
             onchange="applyConfig()"> авто-обрезка старого</label>
      <button class="sec" onclick="applyConfig()">Применить</button>
      <div class="hint" id="cfgInfo" style="width:100%"></div>
    </div>

    <!-- Накопительная статистика токенов/стоимости + заполнение окна -->
    <div id="stats" class="card">
      <span><span class="k">окно:</span> <b id="stCtx">—</b></span>
      <div class="bar" id="stBar"><i></i></div>
      <span><span class="k">∑ запрос:</span> <b id="stPrompt">0</b></span>
      <span><span class="k">∑ ответ:</span> <b id="stCompl">0</b></span>
      <span><span class="k">∑ стоимость:</span> <b id="stCost">$0.000000</b></span>
    </div>
    <div id="log" class="card"></div>
    <div class="row">
      <input id="msg" placeholder="Сообщение… Enter — отправить" autocomplete="off">
      <button id="send" onclick="send()">Отправить</button>
      <button class="sec" onclick="backToList()">← К чатам</button>
    </div>
  </div>

<script>
let user = null;        // {id, name}
let sessionId = null;   // активный чат
let sessions = [];      // последний полученный список чатов пользователя

// Имя пользователя и последний чат запоминаем в браузере (localStorage),
// чтобы после перезапуска сервера / обновления вкладки автоматически
// вернуться к своим чатам, а не на пустой экран входа.
const LS_USER = 'day8_user', LS_SESSION = 'day8_session';

const $ = id => document.getElementById(id);
function show(id, on){ $(id).classList.toggle('hidden', !on); }
function esc(s){ return (s ?? '').toString()
  .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function add(role, text, cls){
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.innerHTML = '<span class="role">' + esc(role) + '</span>' + esc(text);
  $('log').appendChild(d);
  $('log').scrollTop = $('log').scrollHeight;
}

async function login(){
  const name = $('name').value.trim();
  if(!name) return;
  const r = await fetch('/login', {method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify({name})});
  const data = await r.json();
  if(!r.ok){ alert(data.error || 'Ошибка входа'); return; }
  user = data.user;
  localStorage.setItem(LS_USER, user.name);     // запомнить, чтобы вернуться
  $('who').textContent = user.name;
  show('loginCard', false); show('sessionsCard', true); show('chatCard', false);
  sessions = data.sessions || [];
  renderSessions(sessions);
}

function renderSessions(sessions){
  const box = $('sessions'); box.innerHTML = '';
  if(!sessions.length){ box.innerHTML = '<p class="hint">Пока нет чатов — создайте новый.</p>'; return; }
  for(const s of sessions){
    const div = document.createElement('div');
    div.className = 'sess';
    const preview = s.first_user_msg ? esc(s.first_user_msg.slice(0,60)) : '(пустой чат)';
    div.innerHTML = '<span>' + preview + '</span>' +
      '<span class="meta"><span class="pill">' + s.msg_count + ' сообщ.</span> ' +
      esc(s.created_at) + '</span>';
    div.onclick = () => openChat(s.id);
    box.appendChild(div);
  }
}

async function refreshSessions(){
  const r = await fetch('/login', {method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify({name: user.name})});
  const data = await r.json();
  sessions = data.sessions || [];
  renderSessions(sessions);
}

async function newChat(){
  const r = await fetch('/session', {method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify({user_id: user.id})});
  const data = await r.json();
  if(!r.ok){ alert(data.error || 'Ошибка'); return; }
  openChat(data.session_id);
}

async function openChat(sid){
  sessionId = sid;
  localStorage.setItem(LS_SESSION, sid);        // запомнить последний чат
  $('sid').textContent = sid;
  $('log').innerHTML = '';
  show('sessionsCard', false); show('chatCard', true);
  await loadConfig();           // подтянуть текущий лимит/обрезку чата
  // ВОССТАНОВЛЕНИЕ: подтягиваем историю чата из БД и рисуем.
  const r = await fetch('/session/' + sid + '/messages');
  const data = await r.json();
  for(const m of (data.messages || [])){
    add(m.role === 'user' ? 'вы' : 'агент', m.content, m.role === 'user' ? 'user' : 'bot');
  }
  $('msg').focus();
}

function onLimitMode(){
  $('limitInput').disabled = $('useModel').checked;
  applyConfig();
}

function renderConfig(c){
  $('modelLimit').textContent = c.model_limit;
  $('useModel').checked = c.use_model_limit;
  $('autoTrim').checked = c.auto_trim;
  $('limitInput').disabled = c.use_model_limit;
  if(!c.use_model_limit) $('limitInput').value = c.max_context;
  $('cfgInfo').textContent = 'активный лимит: ' + c.max_context +
    ' ток. · резерв под ответ: ' + c.output_reserve +
    ' · обрезка: ' + (c.auto_trim ? 'вкл' : 'выкл (при переполнении — ошибка)');
}

async function loadConfig(){
  const r = await fetch('/session/' + sessionId + '/config');
  if(r.ok) renderConfig(await r.json());
}

async function applyConfig(){
  const useModel = $('useModel').checked;
  const body = {
    max_context: useModel ? null : parseInt($('limitInput').value || '0', 10),
    auto_trim: $('autoTrim').checked
  };
  const r = await fetch('/session/' + sessionId + '/config', {method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  if(r.ok) renderConfig(await r.json());
}

function usd(x){ return '$' + Number(x).toFixed(6); }

function addTokMeta(t, cost){
  const d = document.createElement('div');
  d.className = 'tokmeta';
  let s = 'токены — сообщение ~<b>' + t.message + '</b> · ' +
          'запрос (вся история) <b>' + t.prompt + '</b> · ' +
          'ответ <b>' + t.completion + '</b> = итого <b>' + t.total + '</b>' +
          ' · окно <b>' + t.context_pct + '%</b>' +
          ' (' + t.context_used + '/' + t.context_limit + ')';
  if(t.trimmed > 0){
    s += ' · <span class="trim">обрезано старых реплик: ' + t.trimmed + '</span>';
  }
  // Стоимость этого хода с разбивкой запрос/ответ.
  s += '<br>стоимость хода <b>' + usd(cost.turn_usd) + '</b>' +
       ' (запрос ' + usd(cost.turn_prompt_usd) +
       ' + ответ ' + usd(cost.turn_completion_usd) + ')' +
       ' · накопительно <b>' + usd(cost.cumulative_usd) + '</b>';
  d.innerHTML = s;
  $('log').appendChild(d);
  $('log').scrollTop = $('log').scrollHeight;
}

function updateStats(tokens, cost){
  $('stPrompt').textContent = cost.cumulative_prompt;
  $('stCompl').textContent  = cost.cumulative_completion;
  $('stCost').textContent   = '$' + cost.cumulative_usd.toFixed(6);
  const pct = Math.min(100, tokens.context_pct);
  $('stCtx').textContent = tokens.context_used + ' / ' + tokens.context_limit +
                           ' (' + tokens.context_pct + '%)';
  const bar = $('stBar');
  bar.className = 'bar' + (pct >= 90 ? ' over' : pct >= 70 ? ' warn' : '');
  bar.firstElementChild.style.width = pct + '%';
}

async function send(){
  const text = $('msg').value.trim();
  if(!text) return;
  add('вы', text, 'user');
  $('msg').value = '';
  $('send').disabled = true;
  try{
    const r = await fetch('/chat', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({session_id: sessionId, message: text})});
    const data = await r.json();
    if(!r.ok){
      if(data.overflow){
        add('переполнение', data.error +
          ' (нужно ~' + data.needed + ', лимит ' + data.limit +
          ', резерв ' + data.reserve + ')', 'err');
      } else {
        add('ошибка', data.error || ('HTTP '+r.status), 'err');
      }
      return;
    }
    add('агент', data.reply, 'bot');
    addTokMeta(data.tokens, data.cost);
    updateStats(data.tokens, data.cost);
  }catch(e){ add('ошибка', 'Сетевая ошибка: ' + e, 'err'); }
  finally{ $('send').disabled = false; $('msg').focus(); }
}

function backToList(){
  localStorage.removeItem(LS_SESSION);          // вышли из чата — забыли его
  show('chatCard', false); show('sessionsCard', true);
  refreshSessions();
}
function logout(){
  user = null; sessionId = null; sessions = [];
  localStorage.removeItem(LS_USER);
  localStorage.removeItem(LS_SESSION);
  show('sessionsCard', false); show('chatCard', false); show('loginCard', true);
  $('name').focus();
}

// Авто-вход при загрузке: если в браузере сохранено имя — входим под ним и,
// если сохранён последний чат и он ещё существует, сразу открываем его.
// Так после перезапуска сервера чаты остаются доступны без повторного ввода.
async function autoLogin(){
  const name = localStorage.getItem(LS_USER);
  if(!name){ $('name').focus(); return; }
  $('name').value = name;
  await login();
  const last = localStorage.getItem(LS_SESSION);
  if(last && sessions.some(s => s.id === last)){
    openChat(last);
  }
}

$('name').addEventListener('keydown', e => { if(e.key==='Enter') login(); });
$('msg').addEventListener('keydown', e => { if(e.key==='Enter') send(); });
$('limitInput').addEventListener('change', () => { if(!$('useModel').checked) applyConfig(); });
autoLogin();
</script>
</body>
</html>
"""
