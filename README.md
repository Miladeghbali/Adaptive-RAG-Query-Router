# Adaptive RAG Router — OpenRouter + config.json

در این نسخه API Key از رابط گرافیکی گرفته نمی‌شود و مستقیماً از فایل `config.json` خوانده می‌شود.

## 1. تنظیم API Key

فایل:

```text
config.example.json
```

را کپی کنید و نام کپی را به:

```text
config.json
```

تغییر دهید.

سپس:

```json
{
  "openrouter_api_key": "sk-or-v1-...",
  "model": "openai/gpt-5.5"
}
```

API Key واقعی خود را وارد کنید.

## 2. اجرا

```bash
python app.py
```

## 3. نکته امنیتی مهم

`config.json` داخل `.gitignore` قرار گرفته تا اگر پروژه را با Git ارسال کردید، کلید API ناخواسته commit نشود.

**API Key را داخل `app.py` قرار ندهید.**

## 4. نقش OpenRouter LLM

LLM واقعی برای موارد زیر استفاده می‌شود:

- تشخیص Short / Complex / Normal
- Query Expansion
- Query Decomposition
- تولید Hypothetical Document در HyDE
- تولید پاسخ نهایی بر اساس Context

## 5. منطق تمرین

Short:

```text
Question
 → LLM
 → Query Expansion
 → STOP
```

Complex:

```text
Question
 → LLM
 → Query Decomposition
 → STOP
```

Normal:

```text
Question
 → LLM
 → Retrieval
 → کافی؟
    ├─ بله → Answer
    └─ خیر → HyDE → Retrieval مجدد → Answer
```

## 6. Retrieval

برای اینکه پروژه مستقل و ساده باقی بماند، Retrieval فعلاً یک Retriever واژگانی ساده است.

در مرحله بعد می‌توانیم آن را به Embedding + Vector DB واقعی مثل FAISS یا Chroma تبدیل کنیم.


## نسخه جدید: UI بدون هنگ

کل عملیات OpenRouter داخل یک thread جدا اجرا می‌شود؛ بنابراین هنگام انتظار برای LLM پنجره Tkinter هنگ نمی‌کند.

در GUI وضعیت زیر نمایش داده می‌شود:

`⏳ در حال ارتباط با OpenRouter و اجرای LLM...`

دکمه اجرا نیز هنگام پردازش غیرفعال است و بعد از پایان دوباره فعال می‌شود.

### خطای 401

اگر `401 / User not found` دیدید، مشکل از GUI نیست؛ OpenRouter کلید احراز هویت را قبول نکرده است. `config.json` را بررسی کنید و مطمئن شوید کلید OpenRouter معتبر است و معمولاً با `sk-or-v1-` شروع می‌شود. کلید OpenAI مستقیم را به جای کلید OpenRouter قرار ندهید.


## تست ارتباط با OpenRouter

دکمه **تست ارتباط** یک درخواست بسیار کوچک واقعی به OpenRouter می‌فرستد؛ بنابراین هم API Key و هم مدل انتخاب‌شده را تست می‌کند.

خطاها تفکیک می‌شوند:

- `401` → مشکل API Key / احراز هویت
- `402` → مدل رایگان نیست یا اعتبار کافی نیست
- `404` → مدل پیدا نشد یا نام مدل اشتباه است
- `429` → Rate Limit / ظرفیت / سهمیه
- سایر خطاها → جزئیات خام OpenRouter نمایش داده می‌شود

### حساب رایگان

در OpenRouter مدل‌های رایگان وجود دارند و `openrouter/free` یک Router رایگان است که از بین مدل‌های رایگان موجود انتخاب می‌کند. وضعیت مدل‌های رایگان ممکن است تغییر کند. برای حساب رایگان، مقدار `openrouter/free` انتخاب مناسبی برای تست اولیه است.
