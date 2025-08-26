@echo off
chcp 65001 >nul
title 🎭 Анализатор изображений актеров

echo.
echo ========================================
echo 🎭 Анализатор изображений актеров
echo ========================================
echo.

call venv\Scripts\activate.bat

:: Проверяем зависимости
echo 🔍 Проверка зависимостей...
python -c "import requests, PIL, cv2, numpy, pandas, tqdm" 2>nul
if errorlevel 1 (
    echo ⚠️ Не все зависимости установлены
    echo 📦 Устанавливаем зависимости...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ❌ Ошибка установки зависимостей
        pause
        exit /b 1
    )
)

:: Запускаем GUI
echo.
echo 🚀 Запуск анализатора изображений...
echo.
python image_analyzer_gui.py

:: Если произошла ошибка
if errorlevel 1 (
    echo.
    echo ❌ Ошибка запуска GUI
    echo 💡 Попробуйте запустить вручную: python image_analyzer_gui.py
    pause
)

echo.
echo 👋 Анализатор завершен
pause 