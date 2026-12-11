# -*- coding: utf-8 -*-
"""Настройки бота. Впииши сюда свои ключи и запусти bot.py"""

# 1) Токен твоего бота от @BotFather в Telegram
BOT_TOKEN = "8846543286:AAGuefY3yClSKXXDARyiqzVfOst4rQlV0bc"

# 2) Бесплатный ключ с сайта https://openrouter.ai/keys
OPENROUTER_API_KEY = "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"

# Модель ИИ (должна понимать картинки). Можно заменить на другую с openrouter.ai
MODEL = "nvidia/nemotron-3.5-super-vl:free"

# Запасная модель — если основная не отвечает, бот попробует эту
FALLBACK_MODEL = "qwen/qwen2.5-vl-72b-instruct:free"
