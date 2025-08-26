#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Конфигурационный файл для анализа изображений актеров
Все пути и параметры настройки в одном месте
"""

import os
import json

# ─── Основные настройки ─────────────────────────────────────────

# Имя актера для анализа (изменить здесь для другого актера)
ACTOR_NAME = "Михаил Пореченков"

# Пути к папкам (автоматически формируются на основе имени актера)
def get_actor_folder_name(actor_name: str) -> str:
    """Преобразование имени актера в безопасное имя папки"""
    return actor_name.lower().replace(" ", "_").replace("ё", "е")

# Основная папка с изображениями
ACTOR_FOLDER = get_actor_folder_name(ACTOR_NAME) + "_images"

# Выходные файлы
OUTPUT_CSV = f"{get_actor_folder_name(ACTOR_NAME)}_analysis.csv"
LOG_FILE = f"{get_actor_folder_name(ACTOR_NAME)}_analysis.log"

# ─── Настройки LM Studio ─────────────────────────────────────────

LM_STUDIO_CONFIG = {
    "base_url": "http://localhost:1234/v1",
    "timeout": 30,
    "max_retries": 3,
    "temperature": 0.3,  # Повышенная температура для меньшего копирования шаблона
    "models": [
        "qwen_qwen2.5-vl-7b-instruct",  # Основная модель
        "llava-v1.5-7b",               # Резервная модель 1
        "amoral-gemma3-12b-vision"     # Резервная модель 2
    ]
}

# ─── Настройки обработки изображений ─────────────────────────────

PROCESSING_CONFIG = {
    "max_image_size": 1024,  # Максимальный размер для отправки в модель
    "checkpoint_interval": 10,  # Сохранение промежуточных результатов каждые N файлов
    "supported_formats": [".jpg", ".jpeg", ".png", ".webp", ".jfif"],
    "quality_thresholds": {
        "sharpness_high": 100,   # Порог для высокого качества резкости
        "sharpness_medium": 30   # Порог для среднего качества резкости
    }
}

# ─── Допустимые значения для валидации ─────────────────────────────

VALID_VALUES = {
    "ракурс": ["крупный план", "средний план", "общий план"],
    "угол_съемки": ["фронтальный", "боковой", "снизу", "сверху"],
    "освещение": ["естественное", "искусственное"], 
    "поза": ["стоит", "сидит", "лежит", "неопределено"]
}

# ─── Промпты для анализа ─────────────────────────────────────────

ANALYSIS_PROMPT = """Верни ТОЛЬКО JSON-объект без лишнего текста. Ключи строго такие:
- "ракурс": "крупный план" | "средний план" | "общий план"
- "угол_съемки": "фронтальный" | "боковой" | "снизу" | "сверху"
- "освещение": "естественное" | "искусственное"
- "поза": "стоит" | "сидит" | "лежит" | "неопределено"
- "уверенность": целое 1–10

Не копируй значения из примеров, выбирай по изображению. ТОЛЬКО эти поля.

Шкала уверенности:
10–9 — признаки однозначны, лицо/поза хорошо видны, артефактов нет;
8–7 — есть минорные сомнения (слабая резкость/свет, частичная окклюзия);
6–4 — выраженные сомнения (сильный шум/размытость, неясная поза/угол);
3–1 — почти ничего не видно/контекст неясен.

Формат (пустой шаблон, не образец значений!):
{"ракурс":"","угол_съемки":"","освещение":"","поза":"","уверенность":0}
"""

FALLBACK_PROMPT = """Если предыдущий анализ не удался, попробуй упрощенный вариант.
Определи только основные характеристики человека на изображении.
Ответ в JSON формате без дополнительного текста.
"""

# JSON Schema для валидации ответов модели
JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "image_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ракурс": {
                    "type": "string", 
                    "enum": ["крупный план", "средний план", "общий план"]
                },
                "угол_съемки": {
                    "type": "string", 
                    "enum": ["фронтальный", "боковой", "снизу", "сверху"]
                },
                "освещение": {
                    "type": "string", 
                    "enum": ["естественное", "искусственное"]
                },
                "поза": {
                    "type": "string", 
                    "enum": ["стоит", "сидит", "лежит", "неопределено"]
                },
                "уверенность": {
                    "type": "integer", 
                    "minimum": 1, 
                    "maximum": 10
                }
            },
            "required": ["ракурс", "угол_съемки", "освещение", "поза", "уверенность"]
        }
    }
}

# ─── Настройки логирования ─────────────────────────────────────────

LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(levelname)s - %(message)s",
    "encoding": "utf-8"
}

# ─── Предустановленные конфигурации для разных актеров ─────────────

ACTOR_PRESETS = {
    "Михаил Пореченков": {
        "folder": "михаил_пореченков_images",
        "output": "poreченkov_analysis.csv",
        "log": "poreченkov_analysis.log"
    },
    "Сергей Безруков": {
        "folder": "сергей_безруков_images", 
        "output": "bezrukov_analysis.csv",
        "log": "bezrukov_analysis.log"
    },
    "Сергей Бурунов": {
        "folder": "сергей_бурунов_images",
        "output": "burunov_analysis.csv", 
        "log": "burunov_analysis.log"
    },
    "Марина Александрова": {
        "folder": "марина_александрова_images",
        "output": "alexandrova_analysis.csv",
        "log": "alexandrova_analysis.log"  
    }
}

# ─── Функции для работы с конфигурацией ─────────────────────────────

def get_actor_config(actor_name: str = None) -> dict:
    """Получение конфигурации для конкретного актера"""
    if actor_name is None:
        actor_name = ACTOR_NAME
    
    if actor_name in ACTOR_PRESETS:
        return ACTOR_PRESETS[actor_name]
    else:
        # Автоматическая генерация для нового актера
        safe_name = get_actor_folder_name(actor_name)
        return {
            "folder": f"{safe_name}_images",
            "output": f"{safe_name}_analysis.csv",
            "log": f"{safe_name}_analysis.log"
        }

def get_current_paths() -> dict:
    """Получение текущих путей для выбранного актера"""
    config = get_actor_config(ACTOR_NAME)
    return {
        "input_folder": config["folder"],
        "output_csv": config["output"], 
        "log_file": config["log"],
        "checkpoint_csv": config["output"].replace('.csv', '_checkpoint.csv')
    }

def set_actor(actor_name: str):
    """Изменение текущего актера"""
    global ACTOR_NAME, ACTOR_FOLDER, OUTPUT_CSV, LOG_FILE
    ACTOR_NAME = actor_name
    config = get_actor_config(actor_name)
    ACTOR_FOLDER = config["folder"]
    OUTPUT_CSV = config["output"]
    LOG_FILE = config["log"]

def list_available_actors() -> list:
    """Список доступных актеров с предустановками"""
    return list(ACTOR_PRESETS.keys())

def validate_paths() -> dict:
    """Проверка существования путей и создание недостающих"""
    paths = get_current_paths()
    results = {}
    
    # Проверяем входную папку
    if os.path.exists(paths["input_folder"]):
        results["input_exists"] = True
        # Подсчитываем файлы
        count = 0
        for root, dirs, files in os.walk(paths["input_folder"]):
            count += len([f for f in files if any(f.lower().endswith(ext) for ext in PROCESSING_CONFIG["supported_formats"])])
        results["image_count"] = count
    else:
        results["input_exists"] = False
        results["image_count"] = 0
    
    # Проверяем директорию для выходных файлов
    output_dir = os.path.dirname(paths["output_csv"]) or "."
    results["output_dir_exists"] = os.path.exists(output_dir)
    
    return results

# ─── Дополнительные настройки ─────────────────────────────────────

# Настройки для разных типов анализа
ANALYSIS_MODES = {
    "quick": {
        "checkpoint_interval": 5,
        "max_image_size": 512,
        "timeout": 15
    },
    "standard": {
        "checkpoint_interval": 10, 
        "max_image_size": 1024,
        "timeout": 30
    },
    "detailed": {
        "checkpoint_interval": 3,
        "max_image_size": 1536, 
        "timeout": 60
    }
}

# Текущий режим анализа
CURRENT_MODE = "standard"

def get_mode_config(mode: str = None) -> dict:
    """Получение настроек для режима анализа"""
    if mode is None:
        mode = CURRENT_MODE
    return ANALYSIS_MODES.get(mode, ANALYSIS_MODES["standard"])

# ─── Отладочная информация ─────────────────────────────────────────

def print_config_info():
    """Вывод текущей конфигурации"""
    paths = get_current_paths()
    validation = validate_paths()
    
    print("=" * 60)
    print("📋 КОНФИГУРАЦИЯ АНАЛИЗА ИЗОБРАЖЕНИЙ")
    print("=" * 60)
    print(f"🎭 Актер: {ACTOR_NAME}")
    print(f"📁 Входная папка: {paths['input_folder']}")
    print(f"📊 Выходной файл: {paths['output_csv']}")
    print(f"📝 Лог файл: {paths['log_file']}")
    print()
    print("🔍 СТАТУС ПУТЕЙ:")
    print(f"  Папка существует: {'✅' if validation['input_exists'] else '❌'}")
    print(f"  Найдено изображений: {validation['image_count']}")
    print(f"  Выходная директория: {'✅' if validation['output_dir_exists'] else '❌'}")
    print()
    print("⚙️  НАСТРОЙКИ LM STUDIO:")
    print(f"  URL: {LM_STUDIO_CONFIG['base_url']}")
    print(f"  Основная модель: {LM_STUDIO_CONFIG['models'][0]}")
    print(f"  Таймаут: {LM_STUDIO_CONFIG['timeout']}с")
    print()
    print("📈 РЕЖИМ АНАЛИЗА:", CURRENT_MODE.upper())
    mode_config = get_mode_config()
    print(f"  Макс. размер: {mode_config['max_image_size']}px")
    print(f"  Checkpoint каждые: {mode_config['checkpoint_interval']} файлов")
    print(f"  Таймаут: {mode_config['timeout']}с")
    print("=" * 60)

# ─── Функции для работы с JSON информацией о последнем актере ─────

def load_last_actor_from_json(json_file: str = "last_actor.json"):
    """
    Загружает информацию о последнем скачанном актере из JSON файла
    """
    if not os.path.exists(json_file):
        return None
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Если это список, берем последний элемент
        if isinstance(data, list) and len(data) > 0:
            last_entry = data[-1]
        elif isinstance(data, dict):
            last_entry = data
        else:
            return None
            
        return {
            "actor_name": last_entry.get("last_actor"),
            "base_folder": last_entry.get("base_folder"),
            "large_folder": last_entry.get("large_folder"),
            "timestamp": last_entry.get("timestamp")
        }
    except Exception as e:
        print(f"❌ Ошибка чтения {json_file}: {e}")
        return None


def get_auto_paths_from_json():
    """
    Получает пути для автоматического анализа из JSON файла последнего актера
    """
    last_actor_info = load_last_actor_from_json()
    if not last_actor_info:
        return None
    
    actor_name = last_actor_info["actor_name"]
    base_folder = last_actor_info["base_folder"]
    large_folder = last_actor_info["large_folder"]
    
    if not actor_name or not base_folder:
        return None
    
    # Формируем безопасное имя для файлов
    safe_name = get_actor_folder_name(actor_name)
    
    return {
        "actor_name": actor_name,
        "input_folder": base_folder,
        "large_folder": large_folder,
        "output_csv": f"{safe_name}_auto_analysis.csv",
        "log_file": f"{safe_name}_auto_analysis.log",
        "timestamp": last_actor_info["timestamp"]
    }


def set_actor_from_json():
    """
    Автоматически устанавливает актера из JSON файла последнего скачивания
    """
    json_paths = get_auto_paths_from_json()
    if not json_paths:
        return False
    
    actor_name = json_paths["actor_name"]
    
    # Устанавливаем глобальные переменные
    global ACTOR_NAME, ACTOR_FOLDER, OUTPUT_CSV, LOG_FILE
    ACTOR_NAME = actor_name
    ACTOR_FOLDER = json_paths["input_folder"]
    OUTPUT_CSV = json_paths["output_csv"]
    LOG_FILE = json_paths["log_file"]
    
    return True


if __name__ == "__main__":
    # Тестирование конфигурации
    print_config_info()
    
    print("\n🎭 Доступные актеры:")
    for actor in list_available_actors():
        print(f"  - {actor}")
    
    print(f"\n📊 Допустимые значения анализа:")
    for field, values in VALID_VALUES.items():
        print(f"  {field}: {', '.join(values)}")
    
    # Тестируем загрузку из JSON
    json_info = load_last_actor_from_json()
    if json_info:
        print(f"\n💾 Информация из last_actor.json:")
        print(f"  🎭 Последний актер: {json_info['actor_name']}")
        print(f"  📂 Основная папка: {json_info['base_folder']}")
        print(f"  📂 Папка больших изображений: {json_info['large_folder']}")
        print(f"  ⏰ Время: {json_info['timestamp']}")