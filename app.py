"""Project 1 — Adaptive Query Router for RAG.
Runs without external dependencies in demo mode.
Optionally replace RuleBasedLLM with an LLM provider implementation.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
import math, re

@dataclass
class Document:
    id: str
    text: str

@dataclass
class Result:
    route: str
    output: Any
    retrieved_documents: list[dict]
    reason: str

class RuleBasedLLM:
    """Local demo fallback. Replace these methods with real LLM calls in production."""
    def classify(self, query: str) -> str:
        words = re.findall(r"\w+", query)
        complex_markers = ["و سپس", "بعد", "مقایسه", "تحلیل", "چگونه", "همچنین", "مرحله", "اول", "دوم", "تفاوت"]
        question_marks = query.count("?") + query.count("؟")
        if len(words) <= 4:
            return "short"
        if question_marks >= 2 or any(x in query.lower() for x in complex_markers) or len(words) >= 18:
            return "complex"
        return "normal"

    def expand(self, query: str) -> str:
        return f"لطفاً اطلاعات دقیق و مرتبط دربارهٔ «{query.strip()}» را با تعریف، زمینه و نکات اصلی ارائه کنید."

    def decompose(self, query: str) -> list[str]:
        # Splits explicit Persian coordinating / sequential clauses; otherwise asks generic subquestions.
        parts = re.split(r"\s*(?:\?|؟|،?\s+و سپس\s+|،?\s+بعد(?: از آن)?\s+|؛)\s*", query.strip())
        parts = [p.strip(" .") for p in parts if len(p.strip(" .")) > 3]
        if len(parts) >= 2:
            return [p if p.endswith(("؟", "?")) else p + "؟" for p in parts]
        return [
            f"مفاهیم و اجزای اصلیِ موضوع «{query}» چیست؟",
            f"مراحل یا روش‌های انجام «{query}» کدام‌اند؟",
            f"محدودیت‌ها و معیارهای ارزیابی «{query}» چیست؟",
        ]

    def hypothetical_document(self, query: str) -> str:
        return (f"سند فرضی دربارهٔ {query}: این موضوع شامل تعریف، مراحل اجرایی، "
                "نمونه‌های کاربردی و معیارهای ارزیابی است. برای پاسخ معتبر باید منابع "
                "مرتبط با هر یک از این بخش‌ها بازیابی شوند.")

    def answer(self, query: str, docs: list[Document]) -> str:
        evidence = "\n".join(f"- {d.text}" for d in docs)
        return f"پاسخ مبتنی بر منابع بازیابی‌شده برای «{query}»:\n{evidence}"

class SimpleRetriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[\w‌]+", text.lower()))

    def retrieve(self, query: str, k_top: int = 3) -> list[Document]:
        q = self._tokens(query)
        scored = []
        for doc in self.documents:
            d = self._tokens(doc.text)
            # Jaccard scoring is intentionally dependency-free for the demo.
            score = len(q & d) / max(1, len(q | d))
            if score > 0:
                scored.append((score, doc))
        return [doc for _, doc in sorted(scored, key=lambda x: x[0], reverse=True)[:k_top]]

class AdaptiveRAG:
    def __init__(self, documents: list[Document], k_top: int = 3, threshold: int = 2):
        self.llm = RuleBasedLLM()
        self.retriever = SimpleRetriever(documents)
        self.k_top = k_top
        self.threshold = threshold

    def run(self, query: str) -> Result:
        route = self.llm.classify(query)
        if route == "short":
            return Result(route, self.llm.expand(query), [], "سؤال کوتاه تشخیص داده شد؛ Query Expansion اجرا شد.")
        if route == "complex":
            return Result(route, self.llm.decompose(query), [], "سؤال چندمرحله‌ای/پیچیده تشخیص داده شد؛ Query Decomposition اجرا شد.")

        docs = self.retriever.retrieve(query, self.k_top)
        if len(docs) >= self.threshold:
            return Result("retrieve_success", self.llm.answer(query, docs), [asdict(d) for d in docs],
                          f"{len(docs)} منبع بازیابی شد که به threshold={self.threshold} رسید.")

        hyde_doc = self.llm.hypothetical_document(query)
        # In HyDE, retrieve again using the hypothetical answer/document.
        hyde_docs = self.retriever.retrieve(hyde_doc, self.k_top)
        output = self.llm.answer(query, hyde_docs) if hyde_docs else hyde_doc
        return Result("hyde", output, [asdict(d) for d in hyde_docs],
                      f"بازیابی اولیه ناکافی بود ({len(docs)} < {self.threshold})؛ HyDE اجرا شد.")

SAMPLE_DOCUMENTS = [
    Document("d1", "RAG پاسخ را با بازیابی اسناد مرتبط و استفاده از مدل زبانی تولید می‌کند."),
    Document("d2", "Query expansion برای غنی کردن کوئری‌های کوتاه با واژه‌ها و زمینهٔ مرتبط استفاده می‌شود."),
    Document("d3", "Query decomposition پرسش‌های پیچیده را به چند زیرپرسش مستقل تبدیل می‌کند."),
    Document("d4", "HyDE ابتدا یک سند فرضی تولید می‌کند و سپس با آن بازیابی برداری را بهبود می‌دهد."),
    Document("d5", "برای سنجش کفایت بازیابی می‌توان حداقل تعداد منبع یا آستانهٔ امتیاز تعریف کرد."),
]

def main():
    system = AdaptiveRAG(SAMPLE_DOCUMENTS, k_top=3, threshold=2)
    query = input("سؤال خود را وارد کنید: ").strip()
    print(json.dumps(asdict(system.run(query)), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
