# -*- coding: utf-8 -*-
"""Настройки бота. Ключи берутся из переменных окружения (Render -> Environment)."""
import os

# 1) Токен бота и ключи берутся из переменных окружения Render,
#    чтобы они не попадали на GitHub (иначе ключи автоматически отзывают).
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

# Основной ИИ — Nvidia NIM (ключ с build.nvidia.com)
NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
