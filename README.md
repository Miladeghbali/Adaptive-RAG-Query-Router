# پروژهٔ اول: Adaptive Query Router برای RAG

## اجرا
```bash
python app.py
```

برنامه سه مسیر دارد:
- **short**: اجرای Query Expansion و توقف RAG
- **complex**: اجرای Query Decomposition و توقف RAG
- **retrieve_success**: بازیابی موفق با رسیدن تعداد منابع به `threshold`
- **hyde**: بازیابی ناکافی، تولید سند فرضی با HyDE و بازیابی مجدد

## شخصی‌سازی
- اسناد نمونه در `SAMPLE_DOCUMENTS` قرار دارند.
- `k_top` و `threshold` در تابع `main` قابل تغییرند.
- کلاس `RuleBasedLLM` حالت محلیِ نمایشی است. برای مدل واقعی، متدهای `classify`، `expand`، `decompose`، `hypothetical_document` و `answer` را با فراخوانی LLM دلخواه جایگزین کنید.
