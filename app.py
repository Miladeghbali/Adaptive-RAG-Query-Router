from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable
import json
import re
import threading
import time
import urllib.request
import urllib.error
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText


# ============================================================
# Adaptive Query Router for RAG - Version 2
# LLM Provider: OpenRouter
#
# Improvements:
# - Correct OpenRouter model slug
# - Local/fast query classification (no API call for routing)
# - Streaming final answer
# - Real connect/read timeouts
# - max_completion_tokens limits
# - Responsive Tkinter UI with safe main-thread updates
# - No undefined model_label
# - Better error handling
# - HyDE only when retrieval is genuinely weak
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"

CONNECT_TIMEOUT = 12
READ_TIMEOUT = 60

DEFAULT_TOP_K = 3
MIN_RETRIEVAL_SCORE = 0.01

# Streaming UI refresh interval.
STREAM_UI_INTERVAL_MS = 50


@dataclass
class Document:
    id: str
    text: str


@dataclass
class RetrievedDocument:
    id: str
    text: str
    score: float


@dataclass
class Result:
    route: str
    final_output: Any
    steps: list[str]
    retrieved_documents: list[dict]
    reason: str


def load_config() -> dict:
    """Load API configuration from config.json."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            "فایل config.json پیدا نشد.\n\n"
            "فایل config.example.json را به config.json تغییر نام دهید "
            "و API Key خود را داخل آن قرار دهید."
        )

    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("فایل config.json معتبر نیست.") from exc

    if not isinstance(data, dict):
        raise ValueError("ساختار config.json باید یک JSON object باشد.")

    api_key = str(data.get("openrouter_api_key", "")).strip()
    model = str(data.get("model", DEFAULT_MODEL)).strip() or DEFAULT_MODEL

    if not api_key or api_key.startswith("YOUR_"):
        raise ValueError(
            "OpenRouter API Key در config.json تنظیم نشده است."
        )

    return {
        "api_key": api_key,
        "model": model,
    }


class OpenRouterLLM:
    """Small dependency-free OpenRouter client."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def _make_request(
        self,
        payload: dict,
    ) -> urllib.request.Request:
        return urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(
                payload,
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if payload.get("stream") else "application/json",
                "HTTP-Referer": "http://localhost",
                "X-Title": "Adaptive Query Router for RAG",
            },
            method="POST",
        )

    @staticmethod
    def _read_error(exc: urllib.error.HTTPError) -> str:
        try:
            return exc.read().decode("utf-8", errors="replace")
        except Exception:
            return str(exc)

    def _raise_http_error(self, exc: urllib.error.HTTPError):
        body = self._read_error(exc)

        if exc.code == 401:
            raise RuntimeError(
                "احراز هویت OpenRouter ناموفق است (401).\n\n"
                "API Key داخل config.json را بررسی کنید.\n\n"
                f"پاسخ OpenRouter:\n{body}"
            ) from exc

        if exc.code == 402:
            raise RuntimeError(
                "این مدل برای حساب فعلی قابل استفاده نیست یا اعتبار کافی وجود ندارد.\n\n"
                "برای تست، یک مدل مناسب حساب خود انتخاب کنید.\n\n"
                f"پاسخ OpenRouter:\n{body}"
            ) from exc

        if exc.code == 404:
            raise RuntimeError(
                "مدل انتخاب‌شده در OpenRouter پیدا نشد.\n\n"
                "برای GPT-4o-mini از این مقدار استفاده کنید:\n"
                "openai/gpt-4o-mini\n\n"
                f"پاسخ OpenRouter:\n{body}"
            ) from exc

        if exc.code == 429:
            raise RuntimeError(
                "محدودیت درخواست OpenRouter (429).\n\n"
                "Rate Limit یا ظرفیت مدل را بررسی کنید.\n\n"
                f"پاسخ OpenRouter:\n{body}"
            ) from exc

        raise RuntimeError(
            f"OpenRouter API Error ({exc.code}):\n{body}"
        ) from exc

    def _chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_completion_tokens: int = 300,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "stream": False,
        }

        request = self._make_request(payload)

        try:
            with urllib.request.urlopen(
                request,
                timeout=READ_TIMEOUT,
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc)

        except urllib.error.URLError as exc:
            raise RuntimeError(
                "ارتباط با OpenRouter برقرار نشد یا زمان اتصال تمام شد:\n"
                f"{exc.reason}"
            ) from exc

        except TimeoutError as exc:
            raise RuntimeError(
                "زمان انتظار برای پاسخ OpenRouter تمام شد."
            ) from exc

        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"پاسخ نامعتبر از OpenRouter:\n{result}"
            ) from exc

        if not isinstance(content, str):
            raise RuntimeError("محتوای پاسخ LLM متنی نیست.")

        return content.strip()

    def stream_answer(
        self,
        system: str,
        user: str,
        on_token: Callable[[str], None],
        temperature: float = 0.2,
        max_completion_tokens: int = 500,
    ) -> str:
        """
        Stream answer tokens/chunks through on_token().
        The network work happens in the worker thread.
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "stream": True,
        }

        request = self._make_request(payload)
        parts: list[str] = []

        try:
            with urllib.request.urlopen(
                request,
                timeout=READ_TIMEOUT,
            ) as response:
                while True:
                    raw_line = response.readline()

                    if not raw_line:
                        break

                    line = raw_line.decode(
                        "utf-8",
                        errors="replace",
                    ).strip()

                    if not line or not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        break

                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if "error" in event:
                        raise RuntimeError(
                            f"خطای Streaming از OpenRouter:\n{event['error']}"
                        )

                    choices = event.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    chunk = delta.get("content")

                    if isinstance(chunk, str) and chunk:
                        parts.append(chunk)
                        on_token(chunk)

        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc)

        except urllib.error.URLError as exc:
            raise RuntimeError(
                "ارتباط Streaming با OpenRouter برقرار نشد:\n"
                f"{exc.reason}"
            ) from exc

        except TimeoutError as exc:
            raise RuntimeError(
                "زمان انتظار برای Streaming پاسخ تمام شد."
            ) from exc

        return "".join(parts).strip()

    def test_connection(self) -> str:
        return self._chat(
            "You are a connectivity test. Reply with exactly: OK",
            "Ping",
            temperature=0,
            max_completion_tokens=5,
        )

    def expand(self, query: str) -> str:
        return self._chat(
            """
You are the Query Expansion component of a RAG router.

Expand the user's short Persian query into one richer search query.
Preserve the original intent and add useful context and keywords.
Do NOT answer the question.
Return only the expanded Persian query.
""".strip(),
            query,
            temperature=0.1,
            max_completion_tokens=120,
        )

    def decompose(self, query: str) -> list[str]:
        answer = self._chat(
            """
You are the Query Decomposition component of a RAG router.

Break the complex Persian question into independent, answerable
subquestions.

Return ONLY valid JSON:
["question 1", "question 2", "question 3"]

Do not use markdown fences.
""".strip(),
            query,
            temperature=0.1,
            max_completion_tokens=250,
        )

        try:
            parsed = json.loads(answer)
            if isinstance(parsed, list):
                return [
                    str(x).strip()
                    for x in parsed
                    if str(x).strip()
                ]
        except json.JSONDecodeError:
            pass

        match = re.search(r"\[[\s\S]*\]", answer)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    return [
                        str(x).strip()
                        for x in parsed
                        if str(x).strip()
                    ]
            except json.JSONDecodeError:
                pass

        raise RuntimeError(
            f"خروجی Query Decomposition معتبر نبود:\n{answer}"
        )

    def hypothetical_document(self, query: str) -> str:
        return self._chat(
            """
You are the HyDE component of a RAG system.

Generate a realistic hypothetical Persian document that could answer
the user's question. Include domain terminology, relevant concepts,
and likely information that a real document would contain.

Return only the document.
""".strip(),
            query,
            temperature=0.2,
            max_completion_tokens=300,
        )

    def answer_stream(
        self,
        query: str,
        docs: list[RetrievedDocument],
        on_token: Callable[[str], None],
    ) -> str:
        context = "\n\n".join(
            f"[{doc.id}] {doc.text}"
            for doc in docs
        )

        return self.stream_answer(
            """
You are the final answer component of an academic RAG system.

Answer in Persian using ONLY the retrieved context.
If the context is insufficient, say so.
Do not invent information or sources.
Keep the answer concise and direct.
""".strip(),
            f"Question:\n{query}\n\nContext:\n{context}",
            on_token=on_token,
            temperature=0.15,
            max_completion_tokens=500,
        )


class Retriever:
    """Dependency-free lexical retriever for the project demo."""

    def __init__(self, documents: list[Document]):
        self.documents = documents

    @staticmethod
    def tokens(text: str) -> set[str]:
        normalized = (
            text.lower()
            .replace("ي", "ی")
            .replace("ك", "ک")
            .replace("ۀ", "ه")
        )

        return set(
            re.findall(
                r"[\w‌]+",
                normalized,
                flags=re.UNICODE,
            )
        )

    def retrieve(
        self,
        query: str,
        top_k: int,
    ) -> list[RetrievedDocument]:
        q = self.tokens(query)

        if not q:
            return []

        results: list[RetrievedDocument] = []

        for doc in self.documents:
            d = self.tokens(doc.text)
            intersection = len(q & d)

            if intersection == 0:
                continue

            score = intersection / max(1, len(q | d))

            results.append(
                RetrievedDocument(
                    id=doc.id,
                    text=doc.text,
                    score=round(score, 4),
                )
            )

        results.sort(
            key=lambda x: x.score,
            reverse=True,
        )

        return results[:top_k]


def fast_classify(query: str) -> str:
    """
    Local Router:
    short / complex / normal
    """

    q = query.strip()

    # Persian normalization
    normalized = (
        q.lower()
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ۀ", "ه")
        .replace("ة", "ه")
        .replace("‌", " ")
    )


    complex_patterns = [

        # comparison
        "مقایسه",
        "مقایسه کنید",
        "مقایسه کن",
        "تفاوت",
        "فرق",
        "چه تفاوتی",
        "بررسی تفاوت",

        # pros cons
        "مزایا",
        "معایب",
        "مزایا و معایب",
        "نقاط قوت",
        "نقاط ضعف",

        # analysis
        "تحلیل",
        "تحلیل کنید",
        "بررسی کنید",

        # multi step
        "چگونه",
        "چرا",
        "مراحل",
        "مرحله به مرحله",
        "توضیح دهید",
        "شرح دهید",

        # multiple concepts
        " و ",
        "همچنین",
        "در مقایسه با"
    ]


    # سوال های خیلی طولانی معمولا complex هستند
    words = re.findall(
        r"[\w‌]+",
        normalized,
        flags=re.UNICODE
    )


    if len(words) >= 18:
        return "complex"


    for pattern in complex_patterns:
        if pattern in normalized:
            return "complex"


    if len(words) <= 6:
        return "short"


    return "normal"

class AdaptiveQueryRouter:
    def __init__(
        self,
        llm: OpenRouterLLM,
        documents: list[Document],
        top_k: int = DEFAULT_TOP_K,
    ):
        self.llm = llm
        self.retriever = Retriever(documents)
        self.top_k = max(1, top_k)

    def run(
        self,
        query: str,
        on_token: Callable[[str], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> Result:
        query = query.strip()

        if not query:
            raise ValueError("سؤال نمی‌تواند خالی باشد.")

        route = fast_classify(query)

        if on_stage:
            on_stage(f"Router محلی → {route}")

        # CASE 1: SHORT
        if route == "short":
            if on_stage:
                on_stage("Query Expansion")

            expanded = self.llm.expand(query)

            return Result(
                route="short",
                final_output=expanded,
                steps=[
                    "دریافت سؤال کاربر",
                    "Router محلی → short",
                    "Query Expansion",
                    "پایان — Retrieval اجرا نشد",
                ],
                retrieved_documents=[],
                reason=(
                    "سؤال کوتاه توسط Router محلی تشخیص داده شد؛ "
                    "برای کاهش latency، درخواست classify به LLM ارسال نشد."
                ),
            )

        # CASE 2: COMPLEX
        if route == "complex":
            if on_stage:
                on_stage("Query Decomposition")

            sub_questions = self.llm.decompose(query)

            return Result(
                route="complex",
                final_output=sub_questions,
                steps=[
                    "دریافت سؤال کاربر",
                    "Router محلی → complex",
                    "Query Decomposition",
                    "تولید زیرسؤال‌های مستقل",
                    "پایان — Retrieval اجرا نشد",
                ],
                retrieved_documents=[],
                reason=(
                    "سؤال پیچیده توسط Router محلی تشخیص داده شد و "
                    "به زیرسؤال‌های مستقل تقسیم شد."
                ),
            )

        # CASE 3: NORMAL → RETRIEVE
        steps = [
            "دریافت سؤال کاربر",
            "Router محلی → normal",
            "Retrieval اولیه",
        ]

        if on_stage:
            on_stage("Retrieval اولیه")

        initial_docs = self.retriever.retrieve(
            query,
            self.top_k,
        )

        strongest_score = (
            initial_docs[0].score
            if initial_docs
            else 0.0
        )

        enough = (
            len(initial_docs) >= self.top_k
            and strongest_score >= MIN_RETRIEVAL_SCORE
        )

        if enough:
            steps.extend([
                f"بازیابی {len(initial_docs)} منبع",
                "منابع کافی",
                "LLM → پاسخ نهایی با Streaming",
                "پایان",
            ])

            if on_stage:
                on_stage("LLM → پاسخ نهایی با Streaming")

            final = self.llm.answer_stream(
                query,
                initial_docs,
                on_token or (lambda _: None),
            )

            return Result(
                route="retrieve_success",
                final_output=final,
                steps=steps,
                retrieved_documents=[
                    asdict(x)
                    for x in initial_docs
                ],
                reason=(
                    f"Retrieval به top_k={self.top_k} رسید؛ "
                    "HyDE لازم نبود."
                ),
            )

        # RETRIEVAL INSUFFICIENT → HYDE
        steps.extend([
            f"بازیابی اولیه ناکافی بود ({len(initial_docs)} منبع)",
            "HyDE",
            "LLM → تولید Hypothetical Document",
            "Retrieval مجدد",
        ])

        if on_stage:
            on_stage("Retrieval ناکافی → HyDE")

        hypothetical = self.llm.hypothetical_document(query)

        if on_stage:
            on_stage("Retrieval مجدد")

        hyde_docs = self.retriever.retrieve(
            hypothetical,
            self.top_k,
        )

        steps.extend([
            f"بازیابی مجدد {len(hyde_docs)} منبع",
            "LLM → پاسخ نهایی با Streaming",
            "پایان",
        ])

        if on_stage:
            on_stage("LLM → پاسخ نهایی با Streaming")

        final = self.llm.answer_stream(
            query,
            hyde_docs,
            on_token or (lambda _: None),
        )

        return Result(
            route="hyde",
            final_output=final,
            steps=steps,
            retrieved_documents=[
                asdict(x)
                for x in hyde_docs
            ],
            reason=(
                f"Retrieval اولیه ناکافی بود "
                f"({len(initial_docs)} < {self.top_k} یا score پایین)؛ "
                "HyDE و Retrieval مجدد اجرا شد."
            ),
        )


DOCUMENTS = [
    Document(
        "D1",
        "RAG یا Retrieval Augmented Generation پاسخ را با بازیابی اسناد مرتبط و استفاده از مدل زبانی تولید می‌کند.",
    ),
    Document(
        "D2",
        "Query Expansion برای گسترش کوئری کوتاه و افزودن واژه‌ها و زمینه مرتبط استفاده می‌شود.",
    ),
    Document(
        "D3",
        "Query Decomposition پرسش‌های پیچیده را به چند زیرپرسش مستقل تبدیل می‌کند.",
    ),
    Document(
        "D4",
        "HyDE یا Hypothetical Document Embedding ابتدا یک سند فرضی تولید می‌کند و سپس با آن Retrieval مجدد انجام می‌شود.",
    ),
    Document(
        "D5",
        "در Retrieval می‌توان تعداد نتایج برتر را با پارامتر top_k تعیین کرد.",
    ),
]


class App(tk.Tk):
    BG = "#F4F6FA"
    CARD = "#FFFFFF"
    TEXT = "#172033"
    MUTED = "#667085"
    PRIMARY = "#4F46E5"
    BORDER = "#D9E0EA"
    SUCCESS = "#087443"
    ERROR = "#B42318"

    def __init__(self):
        super().__init__()

        self.title(
            "Adaptive Query Router for RAG — OpenRouter"
        )
        self.geometry("1220x800")
        self.minsize(1050, 700)
        self.configure(bg=self.BG)

        self.last_result: Result | None = None

        # Streaming buffer. Only the Tk main thread touches the widgets.
        self._stream_buffer = ""
        self._stream_update_scheduled = False
        self._stream_active = False

        self._setup_style()
        self._build()

    def _setup_style(self):
        style = ttk.Style(self)

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Primary.TButton",
            font=("Tahoma", 10, "bold"),
            padding=(16, 9),
        )

        style.configure(
            "Secondary.TButton",
            font=("Tahoma", 9),
            padding=(10, 7),
        )

    def card(self, parent, padding=16):
        outer = tk.Frame(
            parent,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        outer.pack(
            fill="both",
            expand=True,
            pady=(0, 12),
        )

        inner = tk.Frame(
            outer,
            bg=self.CARD,
            padx=padding,
            pady=padding,
        )
        inner.pack(
            fill="both",
            expand=True,
        )

        return inner

    def _build(self):
        root = tk.Frame(
            self,
            bg=self.BG,
        )
        root.pack(
            fill="both",
            expand=True,
            padx=24,
            pady=20,
        )

        header = tk.Frame(
            root,
            bg=self.BG,
        )
        header.pack(
            fill="x",
            pady=(0, 16),
        )

        tk.Label(
            header,
            text="Adaptive Query Router",
            bg=self.BG,
            fg=self.TEXT,
            font=("Tahoma", 24, "bold"),
        ).pack(anchor="e")

        tk.Label(
            header,
            text="Fast Router • Streaming • Query Expansion • Decomposition • Retrieval • HyDE",
            bg=self.BG,
            fg=self.MUTED,
            font=("Tahoma", 10),
        ).pack(anchor="e", pady=(3, 0))

        self.badge = tk.Label(
            header,
            text="OpenRouter",
            bg="#EEF2FF",
            fg=self.PRIMARY,
            font=("Tahoma", 10, "bold"),
            padx=14,
            pady=7,
        )
        self.badge.pack(
            side="left",
            anchor="n",
        )

        main = ttk.PanedWindow(
            root,
            orient="horizontal",
        )
        main.pack(
            fill="both",
            expand=True,
        )

        left = tk.Frame(main, bg=self.BG)
        right = tk.Frame(main, bg=self.BG)

        main.add(left, weight=1)
        main.add(right, weight=2)

        self._build_input(left)
        self._build_flow(left)
        self._build_result(right)

    def _build_input(self, parent):
        card = self.card(parent)

        tk.Label(
            card,
            text="۱. تنظیمات",
            bg=self.CARD,
            fg=self.TEXT,
            font=("Tahoma", 12, "bold"),
        ).pack(anchor="e")

        tk.Label(
            card,
            text="API Key فقط از config.json خوانده می‌شود.",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 9),
        ).pack(anchor="e", pady=(3, 8))

        tk.Label(
            card,
            text="Model",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 9),
        ).pack(anchor="e", pady=(4, 3))

        self.model_var = tk.StringVar(value=DEFAULT_MODEL)

        self.model_entry = ttk.Entry(
            card,
            textvariable=self.model_var,
            justify="right",
            font=("Tahoma", 10),
        )
        self.model_entry.pack(fill="x")

        self.model_label = tk.Label(
            card,
            text=DEFAULT_MODEL,
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 8),
            anchor="e",
        )
        self.model_label.pack(fill="x", pady=(3, 0))

        tk.Label(
            card,
            text="برای GPT-4o-mini: openai/gpt-4o-mini",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 8),
        ).pack(anchor="e", pady=(2, 0))

        tk.Label(
            card,
            text="۲. سؤال کاربر",
            bg=self.CARD,
            fg=self.TEXT,
            font=("Tahoma", 12, "bold"),
        ).pack(anchor="e", pady=(15, 0))

        self.query = tk.Text(
            card,
            height=6,
            wrap="word",
            font=("Tahoma", 11),
            bg="#F9FAFC",
            fg=self.TEXT,
            relief="flat",
            padx=10,
            pady=10,
        )
        self.query.pack(fill="x")
        self.query.insert("1.0", "RAG چیست؟")

        buttons = tk.Frame(
            card,
            bg=self.CARD,
        )
        buttons.pack(
            fill="x",
            pady=(11, 0),
        )

        self.run_button = ttk.Button(
            buttons,
            text="اجرای مسیریابی",
            command=self.run,
            style="Primary.TButton",
        )
        self.run_button.pack(side="left")

        self.test_button = ttk.Button(
            buttons,
            text="تست ارتباط",
            command=self.test_connection,
            style="Secondary.TButton",
        )
        self.test_button.pack(side="left", padx=(7, 0))

        ttk.Button(
            buttons,
            text="پاک کردن",
            command=self.clear,
            style="Secondary.TButton",
        ).pack(
            side="left",
            padx=(7, 0),
        )

        self.status = tk.Label(
            card,
            text="آماده",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 9),
            anchor="e",
        )
        self.status.pack(
            fill="x",
            pady=(8, 0),
        )

    def _build_flow(self, parent):
        card = self.card(parent, 15)

        tk.Label(
            card,
            text="۳. مسیر تصمیم‌گیری",
            bg=self.CARD,
            fg=self.TEXT,
            font=("Tahoma", 12, "bold"),
        ).pack(anchor="e")

        items = [
            ("۱", "سؤال کاربر"),
            ("۲", "Router محلی"),
            ("۳", "Short / Complex / Normal"),
            ("۴", "Expansion / Decomposition / Retrieval"),
            ("۵", "در صورت نیاز → HyDE"),
            ("۶", "خروجی نهایی با Streaming"),
        ]

        self.flow = []

        for num, text in items:
            row = tk.Frame(card, bg=self.CARD)
            row.pack(fill="x", pady=4)

            badge = tk.Label(
                row,
                text=num,
                width=3,
                bg="#E9EDFF",
                fg=self.PRIMARY,
                font=("Tahoma", 9, "bold"),
                pady=4,
            )
            badge.pack(
                side="right",
                padx=(7, 0),
            )

            label = tk.Label(
                row,
                text=text,
                bg=self.CARD,
                fg=self.MUTED,
                font=("Tahoma", 9),
                anchor="e",
            )
            label.pack(
                side="right",
                fill="x",
                expand=True,
            )

            self.flow.append((badge, label))

    def _build_result(self, parent):
        card = self.card(parent, 18)

        top = tk.Frame(card, bg=self.CARD)
        top.pack(fill="x")

        tk.Label(
            top,
            text="۴. نتیجه اجرای Router",
            bg=self.CARD,
            fg=self.TEXT,
            font=("Tahoma", 12, "bold"),
        ).pack(side="right")

        self.source_count = tk.Label(
            top,
            text="۰ منبع",
            bg="#F2F4F7",
            fg=self.MUTED,
            font=("Tahoma", 9, "bold"),
            padx=8,
            pady=4,
        )
        self.source_count.pack(side="left")

        self._small_label(card, "دلیل انتخاب مسیر")

        self.reason = tk.Text(
            card,
            height=3,
            wrap="word",
            font=("Tahoma", 10),
            bg="#F8FAFC",
            fg=self.TEXT,
            relief="flat",
            padx=10,
            pady=7,
            state="disabled",
        )
        self.reason.pack(fill="x")

        self._small_label(card, "مراحل اجرا")

        self.steps = ScrolledText(
            card,
            height=8,
            wrap="word",
            font=("Tahoma", 10),
            bg="#F9FAFC",
            fg=self.TEXT,
            relief="flat",
            padx=10,
            pady=8,
        )
        self.steps.pack(fill="x")

        self._small_label(card, "خروجی نهایی")

        self.output = ScrolledText(
            card,
            wrap="word",
            font=("Tahoma", 11),
            bg="#FFFFFF",
            fg=self.TEXT,
            relief="flat",
            padx=11,
            pady=10,
        )
        self.output.pack(
            fill="both",
            expand=True,
        )

        buttons = tk.Frame(card, bg=self.CARD)
        buttons.pack(
            fill="x",
            pady=(9, 0),
        )

        ttk.Button(
            buttons,
            text="کپی خروجی",
            command=self.copy,
            style="Secondary.TButton",
        ).pack(side="left")

        ttk.Button(
            buttons,
            text="نمایش JSON",
            command=self.show_json,
            style="Secondary.TButton",
        ).pack(
            side="left",
            padx=(7, 0),
        )

    def _small_label(self, parent, text):
        tk.Label(
            parent,
            text=text,
            bg=self.CARD,
            fg=self.MUTED,
            font=("Tahoma", 9),
        ).pack(
            anchor="e",
            pady=(11, 3),
        )

    def run(self):
        query = self.query.get("1.0", "end").strip()

        if not query:
            messagebox.showwarning(
                "سؤال خالی",
                "لطفاً سؤال را وارد کنید.",
            )
            return

        try:
            config = load_config()
            model = self.model_var.get().strip() or config["model"]
            config["model"] = model
        except Exception as exc:
            messagebox.showerror(
                "خطای تنظیمات",
                str(exc),
            )
            return

        self.run_button.configure(
            state="disabled",
            text="در حال پردازش...",
        )
        self.test_button.configure(state="disabled")

        self.status.configure(
            text="⏳ در حال اجرای Router...",
            fg=self.PRIMARY,
        )
        self.badge.configure(text="در حال پردازش...")
        self.model_label.configure(text=model)
        self.config(cursor="watch")

        self._stream_active = False
        self._stream_buffer = ""
        self._stream_update_scheduled = False

        self.output.delete("1.0", "end")
        self.steps.delete("1.0", "end")

        threading.Thread(
            target=self._worker,
            args=(query, config),
            daemon=True,
        ).start()

    def _worker(self, query: str, config: dict):
        try:
            llm = OpenRouterLLM(
                api_key=config["api_key"],
                model=config["model"],
            )

            router = AdaptiveQueryRouter(
                llm=llm,
                documents=DOCUMENTS,
                top_k=DEFAULT_TOP_K,
            )

            result = router.run(
                query,
                on_token=self._on_stream_token,
                on_stage=self._on_stage,
            )

            self.after(
                0,
                self._finish_success,
                result,
            )

        except Exception as exc:
            self.after(
                0,
                self._finish_error,
                str(exc),
            )

    def _on_stage(self, text: str):
        self.after(
            0,
            self._set_status_from_worker,
            text,
        )

    def _set_status_from_worker(self, text: str):
        self.status.configure(
            text=f"⏳ {text}",
            fg=self.PRIMARY,
        )

    def _on_stream_token(self, token: str):
        """
        Called from worker thread.
        It never touches Tk widgets directly.
        """
        self._stream_buffer += token

        if not self._stream_update_scheduled:
            self._stream_update_scheduled = True
            self.after(
                STREAM_UI_INTERVAL_MS,
                self._flush_stream_buffer,
            )

    def _flush_stream_buffer(self):
        self._stream_update_scheduled = False

        if self._stream_buffer:
            chunk = self._stream_buffer
            self._stream_buffer = ""

            self.output.insert("end", chunk)
            self.output.see("end")

            if not self._stream_active:
                self._stream_active = True

    def _finish_test_connection_state(self):
        self.run_button.configure(state="normal")
        self.test_button.configure(
            state="normal",
            text="تست ارتباط",
        )
        self.config(cursor="")

    def test_connection(self):
        try:
            config = load_config()
            model = self.model_var.get().strip() or config["model"]
            config["model"] = model
        except Exception as exc:
            messagebox.showerror(
                "خطای تنظیمات",
                str(exc),
            )
            return

        self.run_button.configure(state="disabled")
        self.test_button.configure(
            state="disabled",
            text="در حال تست...",
        )

        self.status.configure(
            text="⏳ در حال تست API Key و مدل...",
            fg=self.PRIMARY,
        )
        self.badge.configure(text="تست ارتباط...")
        self.model_label.configure(text=model)
        self.config(cursor="watch")

        threading.Thread(
            target=self._test_worker,
            args=(config,),
            daemon=True,
        ).start()

    def _test_worker(self, config: dict):
        try:
            llm = OpenRouterLLM(
                api_key=config["api_key"],
                model=config["model"],
            )
            reply = llm.test_connection()

            self.after(
                0,
                self._finish_test_success,
                config["model"],
                reply,
            )

        except Exception as exc:
            self.after(
                0,
                self._finish_test_error,
                str(exc),
            )

    def _finish_test_success(self, model: str, reply: str):
        self._finish_test_connection_state()

        self.status.configure(
            text=f"✓ ارتباط برقرار است — مدل: {model}",
            fg=self.SUCCESS,
        )
        self.badge.configure(text="اتصال موفق")

        messagebox.showinfo(
            "تست ارتباط موفق",
            "ارتباط با OpenRouter برقرار است.\n\n"
            f"مدل: {model}\n"
            f"پاسخ تست: {reply}",
        )

    def _finish_test_error(self, error_text: str):
        self._finish_test_connection_state()

        self.status.configure(
            text="✕ تست ارتباط ناموفق بود.",
            fg=self.ERROR,
        )
        self.badge.configure(text="اتصال ناموفق")

        messagebox.showerror(
            "تست ارتباط ناموفق",
            self._explain_connection_error(error_text),
        )

    @staticmethod
    def _explain_connection_error(error_text: str) -> str:
        lower = error_text.lower()

        if "401" in lower or "authentication" in lower or "api key" in lower:
            return (
                "احراز هویت OpenRouter ناموفق است.\n\n"
                "API Key داخل config.json را بررسی کنید.\n\n"
                f"جزئیات:\n{error_text}"
            )

        if "404" in lower or "model" in lower or "not found" in lower:
            return (
                "احتمالاً مدل انتخاب‌شده در دسترس نیست.\n\n"
                "برای GPT-4o-mini مقدار زیر را امتحان کنید:\n"
                "openai/gpt-4o-mini\n\n"
                f"جزئیات:\n{error_text}"
            )

        if "429" in lower:
            return (
                "Rate Limit یا ظرفیت مدل پر شده است.\n\n"
                "چند لحظه بعد دوباره امتحان کنید.\n\n"
                f"جزئیات:\n{error_text}"
            )

        if "402" in lower:
            return (
                "مدل برای حساب فعلی قابل استفاده نیست یا اعتبار کافی وجود ندارد.\n\n"
                f"جزئیات:\n{error_text}"
            )

        return (
            "ارتباط با OpenRouter برقرار نشد.\n\n"
            f"جزئیات:\n{error_text}"
        )

    def _finish_success(self, result: Result):
        # Flush the final buffered streaming chunk.
        self._flush_stream_buffer()

        self.last_result = result
        self.show_result(result)

        self.status.configure(
            text="✓ پردازش با موفقیت انجام شد.",
            fg=self.SUCCESS,
        )
        self.run_button.configure(
            state="normal",
            text="اجرای مسیریابی",
        )
        self.test_button.configure(
            state="normal",
            text="تست ارتباط",
        )
        self.config(cursor="")

    def _finish_error(self, error_text: str):
        self._flush_stream_buffer()

        self.status.configure(
            text="✕ خطا در ارتباط یا پردازش.",
            fg=self.ERROR,
        )
        self.run_button.configure(
            state="normal",
            text="اجرای مسیریابی",
        )
        self.test_button.configure(
            state="normal",
            text="تست ارتباط",
        )
        self.config(cursor="")

        messagebox.showerror(
            "خطا",
            self._explain_connection_error(error_text)
            if any(x in error_text.lower() for x in ["401", "402", "404", "429", "api key", "authentication"])
            else error_text,
        )

    def show_result(self, result: Result):
        titles = {
            "short": "حالت اول: Query Expansion",
            "complex": "حالت دوم: Query Decomposition",
            "retrieve_success": "حالت سوم: Retrieval موفق + Streaming",
            "hyde": "حالت سوم: Retrieval → HyDE → Retrieval + Streaming",
        }

        self.badge.configure(
            text=titles.get(result.route, result.route)
        )

        self.source_count.configure(
            text=f"{len(result.retrieved_documents)} منبع"
        )

        self.reason.configure(state="normal")
        self.reason.delete("1.0", "end")
        self.reason.insert("1.0", result.reason)
        self.reason.configure(state="disabled")

        self.steps.delete("1.0", "end")
        self.steps.insert(
            "1.0",
            "\n".join(
                f"{i}. {step}"
                for i, step in enumerate(result.steps, 1)
            ),
        )

        # For short/complex, the output was not streamed.
        if result.route in {"short", "complex"}:
            self.output.delete("1.0", "end")

            if isinstance(result.final_output, list):
                text = "\n\n".join(
                    f"{i}. {x}"
                    for i, x in enumerate(
                        result.final_output,
                        1,
                    )
                )
            else:
                text = str(result.final_output)

            self.output.insert("1.0", text)

        self.reset_flow()

        if result.route == "hyde":
            self.highlight(2, 3, 4, 5, 6)
        else:
            self.highlight(2, 3, 4, 6)

    def reset_flow(self):
        for badge, label in self.flow:
            badge.configure(
                bg="#E9EDFF",
                fg=self.PRIMARY,
            )
            label.configure(
                fg=self.MUTED,
                font=("Tahoma", 9),
            )

    def highlight(self, *indexes):
        for i in indexes:
            badge, label = self.flow[i - 1]

            badge.configure(
                bg=self.PRIMARY,
                fg="white",
            )

            label.configure(
                fg=self.TEXT,
                font=("Tahoma", 9, "bold"),
            )

    def clear(self):
        self.query.delete("1.0", "end")

        self.reason.configure(state="normal")
        self.reason.delete("1.0", "end")
        self.reason.configure(state="disabled")

        self.steps.delete("1.0", "end")
        self.output.delete("1.0", "end")

        self.source_count.configure(text="۰ منبع")
        self.badge.configure(text="OpenRouter")
        self.status.configure(
            text="آماده",
            fg=self.MUTED,
        )

        self.run_button.configure(
            state="normal",
            text="اجرای مسیریابی",
        )
        self.test_button.configure(
            state="normal",
            text="تست ارتباط",
        )

        self.model_label.configure(
            text=self.model_var.get().strip() or DEFAULT_MODEL
        )

        self.config(cursor="")
        self.reset_flow()
        self.last_result = None

        self._stream_buffer = ""
        self._stream_update_scheduled = False
        self._stream_active = False

    def copy(self):
        text = self.output.get("1.0", "end").strip()

        if not text:
            messagebox.showinfo(
                "کپی",
                "خروجی‌ای وجود ندارد.",
            )
            return

        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()

        messagebox.showinfo(
            "کپی",
            "خروجی کپی شد.",
        )

    def show_json(self):
        if not self.last_result:
            messagebox.showinfo(
                "JSON",
                "ابتدا یک سؤال اجرا کنید.",
            )
            return

        text = json.dumps(
            asdict(self.last_result),
            ensure_ascii=False,
            indent=2,
        )

        window = tk.Toplevel(self)
        window.title("Result JSON")
        window.geometry("850x600")

        box = ScrolledText(
            window,
            wrap="none",
            font=("Consolas", 10),
            bg="#101828",
            fg="#F2F4F7",
            padx=12,
            pady=12,
        )
        box.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=12,
        )

        box.insert("1.0", text)
        box.configure(state="disabled")


if __name__ == "__main__":
    App().mainloop()
