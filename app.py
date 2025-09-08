import os, sys, sqlite3, json, time, re, asyncio, threading
from datetime import datetime
from typing import Dict, List, Any, Optional

# -------------------- GUI --------------------
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QTextEdit,
    QPushButton, QLabel, QListWidget, QListWidgetItem, QSplitter, QTabWidget,
    QFileDialog, QCheckBox, QMessageBox, QFormLayout, QGroupBox
)
from PySide6.QtCore import Qt, QThread, Signal

# -------------------- HTTP / ENV --------------------
import httpx

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

APP_NAME = "SuperAI Portable"
BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "memory.db")
ENV_PATH = os.path.join(BASE_DIR, ".env")

if load_dotenv and os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

# --- Defaults (possono essere cambiati in UI) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL   = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")

TEMPERATURE = 0.2
MEMORY_THRESHOLD = 18  # quando la chat supera tot messaggi, genera riassunto

# -------------------- DB --------------------
def db():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = db()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS conversations(
        id TEXT PRIMARY KEY,
        title TEXT,
        created_at TEXT,
        summary TEXT DEFAULT ''
    )""")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT,
        role TEXT,               -- 'user' | 'assistant'
        content TEXT,
        provider TEXT,           -- 'openai' | 'anthropic' | 'gemini' | 'orchestrator'
        created_at TEXT
    )""")
    conn.commit()

init_db()

def now_iso():
    return datetime.utcnow().isoformat()

def get_or_create_conversation(title_hint: str) -> str:
    # Usa conversazione corrente o creane una nuova per domanda nuova "macro"
    new_id = f"c_{int(time.time()*1000)}"
    title = title_hint[:60] if title_hint else "Nuova conversazione"
    conn = db()
    conn.execute("INSERT INTO conversations(id,title,created_at) VALUES(?,?,?)",
                 (new_id, title, now_iso()))
    conn.commit()
    return new_id

def list_conversations() -> List[Dict[str,Any]]:
    conn = db()
    rows = conn.execute("SELECT id,title,created_at FROM conversations ORDER BY created_at DESC").fetchall()
    return [{"id":r[0],"title":r[1],"created_at":r[2]} for r in rows]

def fetch_history(cid: str, limit: int = 10000) -> List[Dict[str,Any]]:
    conn = db()
    rows = conn.execute("""
        SELECT role, content, provider, created_at
        FROM messages WHERE conversation_id=? ORDER BY id ASC
    """, (cid,)).fetchall()
    hist = [{"role": r[0], "content": r[1], "provider": r[2], "created_at": r[3]} for r in rows]
    return hist[-limit:]

def save_message(cid: str, role: str, content: str, provider: str):
    conn = db()
    conn.execute("INSERT INTO messages(conversation_id,role,content,provider,created_at) VALUES(?,?,?,?,?)",
                 (cid, role, content, provider, now_iso()))
    conn.commit()

def read_summary(cid: str) -> str:
    conn = db()
    row = conn.execute("SELECT summary FROM conversations WHERE id=?", (cid,)).fetchone()
    return row[0] if row and row[0] else ""

def update_summary(cid: str, summary: str):
    conn = db()
    conn.execute("UPDATE conversations SET summary=? WHERE id=?", (summary, cid))
    conn.commit()

# -------------------- Orchestrator core --------------------
def short_followup(text: str) -> bool:
    return len(text.strip()) <= 80 or bool(re.search(r"(e questo\?|e poi\?|invece\?)", text, re.I))

def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())

def majority_consensus(answers: Dict[str,str]) -> Optional[str]:
    norm_map = {}
    for k,v in answers.items():
        norm = normalize_text(v)
        norm_map.setdefault(norm, []).append(k)
    if not norm_map:
        return None
    best_norm, provs = max(norm_map.items(), key=lambda kv: len(kv[1]))
    if len(provs) >= 2:
        ref = provs[0]
        return answers[ref]
    return None

def votes_from_consistency(answers: Dict[str,str], final_text: str) -> Dict[str,str]:
    base = normalize_text(final_text)
    out = {}
    for p, a in answers.items():
        na = normalize_text(a)
        out[p] = "agree" if na in base or base in na else "disagree"
    return out

async def call_openai(prompt: str, ctx_msgs: List[Dict[str,str]]) -> str:
    if not OPENAI_API_KEY:
        return "[OpenAI non configurato]"
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type":"application/json"}
    msgs = [{"role":"system","content":"Sei un assistente preciso, tecnico, e conciso."}]
    for h in ctx_msgs:
        msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role":"user","content": prompt})
    payload = {"model": OPENAI_MODEL, "messages": msgs, "temperature": TEMPERATURE}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()

async def call_anthropic(prompt: str, ctx_msgs: List[Dict[str,str]]) -> str:
    if not ANTHROPIC_API_KEY:
        return "[Anthropic non configurato]"
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }
    msgs = []
    for h in ctx_msgs:
        msgs.append({"role":"user" if h["role"]=="user" else "assistant","content":h["content"]})
    msgs.append({"role":"user","content":prompt})
    payload = {"model": ANTHROPIC_MODEL, "messages": msgs, "max_tokens": 900, "temperature": TEMPERATURE}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        return "".join(part.get("text","") for part in data.get("content",[]) if part.get("type")=="text").strip()

async def call_gemini(prompt: str, ctx_msgs: List[Dict[str,str]]) -> str:
    if not GEMINI_API_KEY:
        return "[Gemini non configurato]"
    base = "https://generativelanguage.googleapis.com/v1beta"
    url = f"{base}/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    contents = []
    for h in ctx_msgs:
        contents.append({"role":"user" if h["role"]=="user" else "model","parts":[{"text":h["content"]}]})
    contents.append({"role":"user","parts":[{"text":prompt}]})
    payload = {"contents": contents, "generationConfig":{"temperature":TEMPERATURE}}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return json.dumps(data)[:600]

async def judge_synthesize(question: str, answers: Dict[str,str], summary: str) -> str:
    judge_prompt = f"""
Sei un arbitro che combina risposte di più modelli. Domanda: {question}
Riassunto conversazione: {summary or "(nessuno)"}

Risposte:
- OpenAI: {answers.get('openai','[n/a]')}
- Anthropic: {answers.get('anthropic','[n/a]')}
- Gemini: {answers.get('gemini','[n/a]')}

Istruzioni:
1) Se c'è accordo, fornisci una sola risposta breve e precisa.
2) Se differiscono, unisci con prudenza e indica punti incerti.
3) Per richieste pratiche (es. costruire un muro), fornisci passo-passo e avvisi di sicurezza essenziali.
4) Max 12 righe.
"""
    if OPENAI_API_KEY:
        return await call_openai(judge_prompt, [])
    if ANTHROPIC_API_KEY:
        return await call_anthropic(judge_prompt, [])
    if GEMINI_API_KEY:
        return await call_gemini(judge_prompt, [])
    return "Impossibile sintetizzare: nessun provider configurato."

async def autosummarize_if_needed(conversation_id: str):
    hist = fetch_history(conversation_id, 10000)
    if len([h for h in hist if h["role"] in ("user","assistant")]) < MEMORY_THRESHOLD:
        return
    core = [h for h in hist if h["role"] in ("user","assistant")][-40:]
    text = ""
    for h in core:
        prefix = "Utente" if h["role"]=="user" else "Assistente"
        text += f"{prefix}: {h['content']}\n"
    prompt = f"""Riassumi la conversazione in <=10 righe con:
- obiettivo utente
- decisioni/risultati
- vincoli rilevanti
- TODO / prossimi passi

Testo:
{text}"""
    if OPENAI_API_KEY:
        summary = await call_openai(prompt, [])
    elif ANTHROPIC_API_KEY:
        summary = await call_anthropic(prompt, [])
    elif GEMINI_API_KEY:
        summary = await call_gemini(prompt, [])
    else:
        summary = ""
    update_summary(conversation_id, summary.strip())

def build_context(cid: str, user_msg: str) -> (List[Dict[str,str]], bool):
    hist = fetch_history(cid, 200)
    summary = read_summary(cid)
    msgs: List[Dict[str,str]] = []
    used_summary = False
    if summary:
        msgs.append({"role":"system","content": f"Riassunto conversazione: {summary}"})
        used_summary = True
    tail = hist if short_followup(user_msg) else hist[-6:]
    for h in tail:
        if h["role"] in ("user","assistant"):
            msgs.append({"role":h["role"],"content":h["content"]})
    return msgs, used_summary

# -------------------- Worker Thread (non blocca UI) --------------------
class ChatWorker(QThread):
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, conversation_id: str, message: str, providers_on: Dict[str,bool], models: Dict[str,str]):
        super().__init__()
        self.conversation_id = conversation_id
        self.message = message
        self.providers_on = providers_on
        self.models = models

    def run(self):
        try:
            result = asyncio.run(self._async_run())
            self.done.emit(result)
        except Exception as e:
            self.error.emit(str(e))

    async def _async_run(self):
        global OPENAI_MODEL, ANTHROPIC_MODEL, GEMINI_MODEL
        OPENAI_MODEL   = self.models.get("openai", OPENAI_MODEL)
        ANTHROPIC_MODEL= self.models.get("anthropic", ANTHROPIC_MODEL)
        GEMINI_MODEL   = self.models.get("gemini", GEMINI_MODEL)

        save_message(self.conversation_id, "user", self.message, "orchestrator")
        ctx_msgs, used_summary = build_context(self.conversation_id, self.message)

        tasks = []
        provs = []
        if self.providers_on.get("openai") and OPENAI_API_KEY:
            tasks.append(asyncio.create_task(call_openai(self.message, ctx_msgs))); provs.append("openai")
        if self.providers_on.get("anthropic") and ANTHROPIC_API_KEY:
            tasks.append(asyncio.create_task(call_anthropic(self.message, ctx_msgs))); provs.append("anthropic")
        if self.providers_on.get("gemini") and GEMINI_API_KEY:
            tasks.append(asyncio.create_task(call_gemini(self.message, ctx_msgs))); provs.append("gemini")

        if not tasks:
            raise RuntimeError("Nessun provider attivo o chiavi mancanti.")

        results = await asyncio.gather(*tasks, return_exceptions=True)
        answers: Dict[str,str] = {}
        for p, res in zip(provs, results):
            if isinstance(res, Exception):
                answers[p] = f"[errore: {res}]"
            else:
                answers[p] = res
                save_message(self.conversation_id, "assistant", res, p)

        maj = majority_consensus(answers)
        if maj:
            final_text = maj
        else:
            final_text = await judge_synthesize(self.message, answers, read_summary(self.conversation_id))

        save_message(self.conversation_id, "assistant", final_text, "orchestrator")
        try:
            await autosummarize_if_needed(self.conversation_id)
        except Exception:
            pass

        return {
            "conversation_id": self.conversation_id,
            "final": final_text,
            "answers": answers,
            "votes": votes_from_consistency(answers, final_text),
            "used_summary": used_summary
        }

# -------------------- GUI App --------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1100, 700)

        # Left: conversations list + API keys/settings
        left = QVBoxLayout()
        self.convo_list = QListWidget()
        self.reload_btn = QPushButton("Aggiorna conversazioni")
        self.new_btn = QPushButton("Nuova conversazione")
        left.addWidget(QLabel("Conversazioni"))
        left.addWidget(self.convo_list)
        ln = QHBoxLayout()
        ln.addWidget(self.reload_btn); ln.addWidget(self.new_btn)
        left.addLayout(ln)

        # Settings box
        settings_box = QGroupBox("Impostazioni & Provider")
        form = QFormLayout()
        self.openai_key = QLineEdit(OPENAI_API_KEY); self.openai_key.setEchoMode(QLineEdit.Password)
        self.openai_model = QLineEdit(OPENAI_MODEL)
        self.ck_openai = QCheckBox("Usa OpenAI"); self.ck_openai.setChecked(bool(OPENAI_API_KEY))

        self.anth_key = QLineEdit(ANTHROPIC_API_KEY); self.anth_key.setEchoMode(QLineEdit.Password)
        self.anth_model = QLineEdit(ANTHROPIC_MODEL)
        self.ck_anth = QCheckBox("Usa Anthropic"); self.ck_anth.setChecked(bool(ANTHROPIC_API_KEY))

        self.gemini_key = QLineEdit(GEMINI_API_KEY); self.gemini_key.setEchoMode(QLineEdit.Password)
        self.gemini_model = QLineEdit(GEMINI_MODEL)
        self.ck_gem = QCheckBox("Usa Gemini"); self.ck_gem.setChecked(bool(GEMINI_API_KEY))

        form.addRow("OpenAI Key:", self.openai_key)
        form.addRow("OpenAI Model:", self.openai_model)
        form.addRow("", self.ck_openai)
        form.addRow("Anthropic Key:", self.anth_key)
        form.addRow("Anthropic Model:", self.anth_model)
        form.addRow("", self.ck_anth)
        form.addRow("Gemini Key:", self.gemini_key)
        form.addRow("Gemini Model:", self.gemini_model)
        form.addRow("", self.ck_gem)
        self.save_env_btn = QPushButton("Salva .env sulla chiavetta")
        form.addRow("", self.save_env_btn)
        settings_box.setLayout(form)
        left.addWidget(settings_box)

        left_wrap = QWidget(); left_wrap.setLayout(left)

        # Right: chat area
        right = QVBoxLayout()
        self.chat_title = QLabel("Chat corrente")
        self.history_view = QTextEdit(); self.history_view.setReadOnly(True)
        self.tabs = QTabWidget()
        self.final_out = QTextEdit(); self.final_out.setReadOnly(True)
        self.tabs.addTab(self.final_out, "Risposta finale")
        self.openai_out = QTextEdit(); self.openai_out.setReadOnly(True)
        self.tabs.addTab(self.openai_out, "OpenAI")
        self.anth_out = QTextEdit(); self.anth_out.setReadOnly(True)
        self.tabs.addTab(self.anth_out, "Anthropic")
        self.gem_out = QTextEdit(); self.gem_out.setReadOnly(True)
        self.tabs.addTab(self.gem_out, "Gemini")
        self.votes_lbl = QLabel("Voti: -")

        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText("Scrivi la tua domanda (informatica, ingegneria, edilizia: anche come costruire un muro, ecc.)")
        self.send_btn = QPushButton("Invia (Enter)")
        self.save_chat_btn = QPushButton("Salva chat")

        right.addWidget(self.chat_title)
        right.addWidget(self.history_view, 2)
        right.addWidget(self.tabs, 3)
        right.addWidget(self.votes_lbl)
        bottom = QHBoxLayout()
        bottom.addWidget(self.input_line)
        bottom.addWidget(self.send_btn)
        bottom.addWidget(self.save_chat_btn)
        right.addLayout(bottom)
        right_wrap = QWidget(); right_wrap.setLayout(right)

        splitter = QSplitter()
        splitter.addWidget(left_wrap); splitter.addWidget(right_wrap)
        splitter.setStretchFactor(1, 3)

        root = QVBoxLayout(); root.addWidget(splitter)
        self.setLayout(root)

        self.current_convo: Optional[str] = None
        self.worker: Optional[ChatWorker] = None

        self.reload_btn.clicked.connect(self.reload_conversations)
        self.new_btn.clicked.connect(self.create_new_conversation)
        self.convo_list.itemClicked.connect(self.pick_conversation)
        self.send_btn.clicked.connect(self.handle_send)
        self.input_line.returnPressed.connect(self.handle_send)
        self.save_env_btn.clicked.connect(self.save_env)
        self.save_chat_btn.clicked.connect(self.save_chat)

        self.reload_conversations()

    def save_env(self):
        global OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_MODEL, ANTHROPIC_MODEL, GEMINI_MODEL
        OPENAI_API_KEY = self.openai_key.text().strip()
        ANTHROPIC_API_KEY = self.anth_key.text().strip()
        GEMINI_API_KEY = self.gemini_key.text().strip()
        OPENAI_MODEL = self.openai_model.text().strip() or OPENAI_MODEL
        ANTHROPIC_MODEL = self.anth_model.text().strip() or ANTHROPIC_MODEL
        GEMINI_MODEL = self.gemini_model.text().strip() or GEMINI_MODEL
        with open(ENV_PATH, "w", encoding="utf-8") as f:
            f.write(f"OPENAI_API_KEY={OPENAI_API_KEY}\n")
            f.write(f"OPENAI_MODEL={OPENAI_MODEL}\n")
            f.write(f"ANTHROPIC_API_KEY={ANTHROPIC_API_KEY}\n")
            f.write(f"ANTHROPIC_MODEL={ANTHROPIC_MODEL}\n")
            f.write(f"GEMINI_API_KEY={GEMINI_API_KEY}\n")
            f.write(f"GEMINI_MODEL={GEMINI_MODEL}\n")
        QMessageBox.information(self, APP_NAME, f"Salvate le impostazioni in {ENV_PATH}.\n(Porta la chiavetta e sei pronto.)")

    def reload_conversations(self):
        self.convo_list.clear()
        for c in list_conversations():
            it = QListWidgetItem(f"{c['title']}  ({c['id']})")
            it.setData(Qt.UserRole, c["id"])
            self.convo_list.addItem(it)

    def create_new_conversation(self):
        title_hint = "Chat " + datetime.now().strftime("%Y-%m-%d %H:%M")
        cid = get_or_create_conversation(title_hint)
        self.current_convo = cid
        self.chat_title.setText(f"Chat: {cid}")
        self.history_view.clear()
        self.final_out.clear(); self.openai_out.clear(); self.anth_out.clear(); self.gem_out.clear()
        self.reload_conversations()

    def pick_conversation(self, item: QListWidgetItem):
        cid = item.data(Qt.UserRole)
        self.current_convo = cid
        self.chat_title.setText(f"Chat: {cid}")
        self.refresh_history_view()

    def refresh_history_view(self):
        if not self.current_convo:
            return
        hist = fetch_history(self.current_convo, 1000)
        txt = []
        for h in hist:
            who = "\U0001F464 Utente" if h["role"]=="user" else f"\U0001F916 {h['provider']}"
            txt.append(f"{who}:\n{h['content']}\n")
        self.history_view.setPlainText("\n".join(txt))

    def handle_send(self):
        msg = self.input_line.text().strip()
        if not msg:
            return
        if not self.current_convo:
            self.create_new_conversation()
        providers_on = {
            "openai": self.ck_openai.isChecked() and bool(self.openai_key.text().strip()),
            "anthropic": self.ck_anth.isChecked() and bool(self.anth_key.text().strip()),
            "gemini": self.ck_gem.isChecked() and bool(self.gemini_key.text().strip()),
        }
        if not any(providers_on.values()):
            QMessageBox.warning(self, APP_NAME, "Attiva almeno un provider e inserisci le API key.")
            return

        models = {
            "openai": self.openai_model.text().strip() or OPENAI_MODEL,
            "anthropic": self.anth_model.text().strip() or ANTHROPIC_MODEL,
            "gemini": self.gemini_model.text().strip() or GEMINI_MODEL,
        }
        self.send_btn.setEnabled(False)
        self.input_line.setEnabled(False)
        self.worker = ChatWorker(self.current_convo, msg, providers_on, models)
        self.worker.done.connect(self.on_done)
        self.worker.error.connect(self.on_error)
        self.worker.start()

    def on_done(self, result: dict):
        self.send_btn.setEnabled(True)
        self.input_line.setEnabled(True)
        self.input_line.clear()
        self.refresh_history_view()
        self.final_out.setPlainText(result.get("final",""))
        self.openai_out.setPlainText(result.get("answers",{}).get("openai","(n/a)"))
        self.anth_out.setPlainText(result.get("answers",{}).get("anthropic","(n/a)"))
        self.gem_out.setPlainText(result.get("answers",{}).get("gemini","(n/a)"))
        self.votes_lbl.setText("Voti: " + ", ".join(f"{k}:{v}" for k,v in result.get("votes",{}).items()))

    def on_error(self, err: str):
        self.send_btn.setEnabled(True)
        self.input_line.setEnabled(True)
        QMessageBox.critical(self, APP_NAME, f"Errore: {err}")

    def save_chat(self):
        if not self.current_convo:
            QMessageBox.warning(self, APP_NAME, "Nessuna conversazione da salvare.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Salva conversazione", "", "Text Files (*.txt);;Zip Files (*.zip)")
        if not path:
            return
        hist = fetch_history(self.current_convo, 10000)
        lines = []
        for h in hist:
            who = "Utente" if h["role"]=="user" else f"Assistente ({h['provider']})"
            lines.append(f"{who}: {h['content']}")
        text = "\n\n".join(lines)
        if path.endswith('.zip'):
            from zipfile import ZipFile
            with ZipFile(path, 'w') as z:
                z.writestr('conversation.txt', text)
        else:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        QMessageBox.information(self, APP_NAME, f"Conversazione salvata in {path}")

def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
