# -*- coding: utf-8 -*-
"""Телеграм-бот «ГДЗ»: решает задания по фото и тексту с помощью ИИ."""
import asyncio
import base64
import os
import re

import httpx
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command
from aiogram.types import (
    Message,
    CallbackQuery,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
)
from aiogram.client.session.aiohttp import AiohttpSession

import config

# ---------------------------------------------------------------- предметы

SUBJECTS = {
    "math": "Математика",
    "rus": "Русский язык",
    "eng": "Английский язык",
    "bio": "Биология",
    "geo": "География",
}

# выбранный предмет для каждого пользователя
user_subject: dict[int, str] = {}


def subject_prompt(subject: str) -> str:
    return (
        "Ты — помощник-ГДЗ для школьника. Решай задания по предмету "
        f"«{SUBJECTS[subject]}». "
        "Отвечай на русском языке (а для английского языка — с переводом). "
        "Оформляй ответ КРАСИВО, ПРАВИЛЬНО и КРАТКО:\n"
        "— Если на фото несколько задач — реши КАЖДУЮ по порядку. "
        "Каждую задачу начинай с жирного заголовка: «**1. Вычисление.**», "
        "«**2. Задача.**» и т.д.\n"
        "— Решение пиши короткими шагами, только суть, без воды. "
        "В конце каждой задачи строка «**Ответ:** …».\n"
        "— Выделяй жирным **вот так** важные результаты. "
        "Проверку делай одной строкой в скобках, где уместно.\n"
        "— Дроби пиши как a/b, корни как √, используй ≈, ×, ÷, °. "
        "НЕ используй LaTeX и формулы в $...$ — только обычный текст. "
        "Смешанные числа читай внимательно: «3 6/13» — это 3 целых 6/13, "
        "то есть 45/13, а не 6/13. Деление заменяй умножением на перевёрнутую дробь. "
        "Перед ответом перепроверь каждое действие отдельно. Ошибки недопустимы.\n"
        "Если задание на фото нечитаемое — попроси прислать фото получше."
    )


def subjects_keyboard() -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text=name, callback_data=f"subj:{code}")]
        for code, name in SUBJECTS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def clean_text(t: str) -> str:
    """Превращает LaTeX-разметку от нейросети в обычный понятный текст."""
    t = re.sub(r"\^\{?\\circ\}?", "°", t)                # ^\circ -> градус
    t = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", t)  # \frac{a}{b} -> a/b
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)           # \text{C} -> C
    for a, b in {
        "\\times": "×", "\\cdot": "·", "\\div": "÷", "\\pm": "±",
        "\\leq": "≤", "\\le": "≤", "\\geq": "≥", "\\ge": "≥",
        "\\neq": "≠", "\\ne": "≠", "\\approx": "≈", "\\pi": "π",
        "\\sqrt": "√", "\\rightarrow": "→", "\\Rightarrow": "⇒",
        "\\Leftrightarrow": "⇔", "\\to": "→", "\\dots": "...", "\\ldots": "...",
        "\\left|": "|", "\\right|": "|",
        "\\left(": "(", "\\right)": ")", "\\left": "", "\\right": "",
        "\\,": " ", "\\;": " ", "\\!": "", "\\ ": " ",
    }.items():
        t = t.replace(a, b)
    t = re.sub(r"\$\$?", "", t)          # знаки доллара вокруг формул
    t = re.sub(r"\\[a-zA-Z]+", "", t)    # остальные LaTeX-команды
    t = re.sub(r"[{}]", "", t)           # лишние фигурные скобки
    return t


def to_html(t: str) -> str:
    """**жирный** -> <b>жирный</b>, остальное экранируем для Telegram HTML."""
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    return t


def current_subject(user_id: int) -> str:
    return user_subject.get(user_id, "math")


# ---------------------------------------------------------------- ИИ

async def ask_ai(user_id: int, text: str | None, image_bytes: bytes | None) -> str:
    content: list | str
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode()
        content = [
            {"type": "text", "text": text or "Реши задание на фото."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
    else:
        content = text

    messages = [
        {"role": "system", "content": subject_prompt(current_subject(user_id))},
        {"role": "user", "content": content},
    ]

    # Провайдер — Nvidia NIM
    providers: list[tuple[str, str, str, dict]] = []
    if config.NVIDIA_API_KEY:
        providers.append((
            "https://integrate.api.nvidia.com/v1/chat/completions",
            config.NVIDIA_API_KEY,
            config.NVIDIA_MODEL,
            {"chat_template_kwargs": {"enable_thinking": False}},
        ))

    last_error: Exception | None = None
    for url, key, model, extra in providers:
        body = {"model": model, "messages": messages, "max_tokens": 4096, **extra}
        for attempt in range(3):  # 503 и другие сбои сервера — повторяем
            try:
                async with httpx.AsyncClient(timeout=120) as client:
                    resp = await client.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                last_error = e
                status = getattr(getattr(e, "response", None), "status_code", 0)
                if status and status < 500:
                    break  # ошибка ключа/запроса — повторы не помогут
                if attempt < 2:
                    await asyncio.sleep(3 * (attempt + 1))
    if last_error is None:
        raise RuntimeError(
            "Ключ NVIDIA_API_KEY не найден. Добавь его на Render -> Environment"
        )
    raise last_error


# ---------------------------------------------------------------- бот

def make_bot() -> Bot:
    # прокси нужен только на бесплатном PythonAnywhere (переменная PROXY_URL)
    proxy = os.environ.get("PROXY_URL", "")
    if proxy:
        return Bot(token=config.BOT_TOKEN, session=AiohttpSession(proxy=proxy))
    return Bot(token=config.BOT_TOKEN)


bot = make_bot()
dp = Dispatcher()


@dp.message(CommandStart())
async def start(message: Message):
    user_subject[message.from_user.id] = "math"
    await message.answer(
        "👋 Привет! Я бот-ГДЗ.\n\n"
        "Выбери предмет, а потом пришли задание текстом или фото — "
        "я пришлю ответ и решение по шагам.",
        reply_markup=subjects_keyboard(),
    )


@dp.message(Command("subject"))
async def change_subject(message: Message):
    await message.answer("Выбери предмет:", reply_markup=subjects_keyboard())


@dp.callback_query(F.data.startswith("subj:"))
async def pick_subject(call: CallbackQuery):
    code = call.data.split(":", 1)[1]
    if code in SUBJECTS:
        user_subject[call.from_user.id] = code
        await call.message.answer(f"✅ Предмет: {SUBJECTS[code]}\nПрисылай задание!")
    await call.answer()


@dp.message(F.photo)
async def on_photo(message: Message):
    await solve(message, text=message.caption)


@dp.message(F.text)
async def on_text(message: Message):
    await solve(message, text=message.text)


async def solve(message: Message, text: str | None):
    wait = await message.answer("⏳ Думаю над заданием...")
    try:
        photo_bytes = None
        if message.photo:
            file = await bot.get_file(message.photo[-1].file_id)
            buf = await bot.download_file(file.file_path)
            photo_bytes = buf.read()
        answer = await ask_ai(message.from_user.id, text, photo_bytes)
        answer = clean_text(answer)
    except Exception as e:
        if "503" in str(e) or "502" in str(e) or "504" in str(e):
            answer = (
                "⏳ Сервер ИИ сейчас перегружен.\n"
                "Подожди минуту и отправь задание ещё раз."
            )
        else:
            answer = (
                "❌ Не удалось получить ответ.\n"
                f"Причина: {e}\n\n"
                "Попробуй отправить задание ещё раз."
            )
    # Telegram не принимает сообщения длиннее 4096 символов — делим по абзацам
    parts: list[str] = []
    for para in answer.split("\n\n"):
        if parts and len(parts[-1]) + len(para) + 2 <= 4000:
            parts[-1] += "\n\n" + para
        else:
            parts.append(para)
    for part in parts:
        try:
            await message.answer(to_html(part), parse_mode="HTML")
        except Exception:
            await message.answer(part)  # без форматирования, если HTML не принят
    await wait.delete()


# ---------------------------------------------------------------- пульс для Render

async def ping_handler(request: web.Request) -> web.Response:
    return web.Response(text="Bot is running")


async def start_web():
    port = int(os.environ.get("PORT", "8000"))
    app = web.Application()
    app.router.add_get("/", ping_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()


async def main():
    print("Бот запущен!")
    await asyncio.gather(start_web(), dp.start_polling(bot))


if __name__ == "__main__":
    asyncio.run(main())
