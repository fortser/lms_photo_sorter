#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Автоматический анализ изображений актеров
Создает базу данных характеристик для оценки сбалансированности датасета
Использует локальные VL-модели через LM Studio API
"""

import os
import json
import csv
import hashlib
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import requests
import cv2
import numpy as np
from PIL import Image, ImageStat
from tqdm import tqdm
import pandas as pd

# Импорт конфигурации
try:
    from config import (
        LM_STUDIO_CONFIG, PROCESSING_CONFIG, VALID_VALUES, 
        ANALYSIS_PROMPT, FALLBACK_PROMPT, LOGGING_CONFIG, JSON_SCHEMA,
        get_current_paths, get_mode_config, print_config_info,
        ACTOR_NAME, list_available_actors, set_actor,
        get_auto_paths_from_json, load_last_actor_from_json
    )
    CONFIG_LOADED = True
except ImportError:
    CONFIG_LOADED = False
    # Fallback конфигурация если config.py не найден
    LM_STUDIO_CONFIG = {
        "base_url": "http://localhost:1234/v1",
        "timeout": 30,
        "max_retries": 3,
        "models": ["qwen_qwen2.5-vl-7b-instruct", "llava-v1.5-7b"]
    }
    PROCESSING_CONFIG = {
        "max_image_size": 1024,
        "checkpoint_interval": 10,
        "supported_formats": [".jpg", ".jpeg", ".png", ".webp", ".jfif"],
        "quality_thresholds": {"sharpness_high": 100, "sharpness_medium": 30}
    }
    VALID_VALUES = {
        "ракурс": ["крупный план", "средний план", "общий план"],
        "угол_съемки": ["фронтальный", "боковой", "снизу", "сверху"],
        "освещение": ["естественное", "искусственное"], 
        "поза": ["стоит", "сидит", "лежит", "неопределено"]
    }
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
    JSON_SCHEMA = {
        "type": "json_schema",
        "json_schema": {
            "name": "image_analysis",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ракурс": {"type": "string", "enum": ["крупный план", "средний план", "общий план"]},
                    "угол_съемки": {"type": "string", "enum": ["фронтальный", "боковой", "снизу", "сверху"]},
                    "освещение": {"type": "string", "enum": ["естественное", "искусственное"]},
                    "поза": {"type": "string", "enum": ["стоит", "сидит", "лежит", "неопределено"]},
                    "уверенность": {"type": "integer", "minimum": 1, "maximum": 10}
                },
                "required": ["ракурс", "угол_съемки", "освещение", "поза", "уверенность"]
            }
        }
    }

# ─── Настройка логирования ─────────────────────────────────

def setup_logging(log_file: str = "image_analysis.log"):
    """Настройка логирования"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ─── Технический анализ изображений ─────────────────────────

def imread_unicode(image_path: str):
    """Чтение изображения с поддержкой Unicode путей"""
    try:
        # Используем numpy для чтения файлов с русскими именами
        img_array = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except:
        return None

def get_image_technical_params(image_path: str) -> Dict:
    """Получение технических параметров изображения"""
    try:
        with Image.open(image_path) as img:
            # Основные параметры
            width, height = img.size
            file_size_mb = round(os.path.getsize(image_path) / (1024 * 1024), 2)
            
            # Анализ качества через Unicode-совместимый метод
            img_cv = imread_unicode(image_path)
            if img_cv is not None:
                sharpness = calculate_sharpness(img_cv)
                brightness = calculate_brightness(img_cv)
            else:
                sharpness = "неопределено"
                brightness = 0.0
            
            return {
                "width": width,
                "height": height, 
                "file_size_mb": file_size_mb,
                "качество_резкости": sharpness,
                "яркость_средняя": brightness
            }
    except Exception as e:
        logger.error(f"Ошибка анализа технических параметров {image_path}: {e}")
        return {
            "width": 0,
            "height": 0,
            "file_size_mb": 0.0,
            "качество_резкости": "ошибка",
            "яркость_средняя": 0.0
        }

def calculate_sharpness(image) -> str:
    """Оценка резкости изображения"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        if laplacian_var > PROCESSING_CONFIG["quality_thresholds"]["sharpness_high"]:
            return "высокое"
        elif laplacian_var > PROCESSING_CONFIG["quality_thresholds"]["sharpness_medium"]:
            return "среднее"
        else:
            return "низкое"
    except:
        return "ошибка"

def calculate_brightness(image) -> float:
    """Средняя яркость изображения"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return round(np.mean(gray), 1)
    except:
        return 0.0

# ─── Работа с LM Studio API ─────────────────────────────────

def check_lm_studio_availability() -> bool:
    """Проверка доступности LM Studio"""
    try:
        response = requests.get(
            f"{LM_STUDIO_CONFIG['base_url']}/models",
            timeout=5
        )
        return response.status_code == 200
    except:
        return False

def query_lm_studio(image_path: str, custom_prompt: str = None, model_name: str = None) -> Optional[Dict]:
    """Отправка изображения в LM Studio для анализа"""
    if not check_lm_studio_availability():
        logger.error("LM Studio недоступен")
        return None
    
    # Подготовка изображения
    processed_image = prepare_image_for_analysis(image_path)
    if not processed_image:
        return None
    
    # Используем кастомные параметры или значения по умолчанию
    prompt = custom_prompt or ANALYSIS_PROMPT
    model = model_name or LM_STUDIO_CONFIG["models"][0]
    
    try:
        # Кодирование изображения в base64
        import base64
        with open(processed_image, "rb") as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
        
        # Запрос к LM Studio с JSON Schema
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_base64}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 200,
            "temperature": LM_STUDIO_CONFIG.get("temperature", 0.3),
            "response_format": JSON_SCHEMA
        }
        
        response = requests.post(
            f"{LM_STUDIO_CONFIG['base_url']}/chat/completions",
            json=payload,
            timeout=LM_STUDIO_CONFIG["timeout"]
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            return parse_model_response(content)
        else:
            logger.error(f"Ошибка API LM Studio: {response.status_code}")
            return None
            
    except Exception as e:
        logger.error(f"Ошибка запроса к LM Studio: {e}")
        return None
    finally:
        # Удаляем временный файл если создавался
        if processed_image != image_path and os.path.exists(processed_image):
            os.remove(processed_image)

def prepare_image_for_analysis(image_path: str) -> Optional[str]:
    """Подготовка изображения для анализа (сжатие если нужно)"""
    try:
        with Image.open(image_path) as img:
            # Проверяем размер
            max_size = PROCESSING_CONFIG["max_image_size"]
            if max(img.size) <= max_size:
                return image_path
            
            # Сжимаем изображение
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Сохраняем во временный файл
            temp_path = f"temp_{os.path.basename(image_path)}"
            img.save(temp_path, "JPEG", quality=95)
            return temp_path
            
    except Exception as e:
        logger.error(f"Ошибка подготовки изображения {image_path}: {e}")
        return None

def parse_model_response(response: str) -> Optional[Dict]:
    """Парсинг и валидация JSON ответа от модели"""
    try:
        # Попытка прямого парсинга
        data = json.loads(response.strip())
        
        # Валидация полей
        if validate_analysis_result(data):
            return normalize_response(data)
        else:
            logger.warning(f"Невалидный ответ модели: {data}")
            return get_default_analysis_result()
            
    except json.JSONDecodeError:
        # Попытка исправить частые ошибки
        cleaned_response = clean_json_response(response)
        try:
            data = json.loads(cleaned_response)
            if validate_analysis_result(data):
                return normalize_response(data)
        except:
            pass
        
        logger.error(f"Не удалось распарсить ответ: {response}")
        return get_default_analysis_result()

def clean_json_response(response: str) -> str:
    """Очистка ответа от частых ошибок форматирования"""
    # Удаляем лишний текст до и после JSON
    import re
    
    # Ищем JSON блок
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        response = json_match.group()
    
    # Исправляем частые ошибки
    response = response.replace("'", '"')  # Одинарные кавычки
    response = re.sub(r',\s*}', '}', response)  # Лишние запятые
    response = re.sub(r',\s*]', ']', response)  # Лишние запятые в массивах
    
    return response

def validate_analysis_result(result: Dict) -> bool:
    """Проверка корректности результата анализа"""
    required_fields = ["ракурс", "угол_съемки", "освещение", "поза", "уверенность"]
    
    # Проверяем наличие всех полей
    for field in required_fields:
        if field not in result:
            return False
    
    # Проверяем допустимые значения
    for field, valid_values in VALID_VALUES.items():
        if result.get(field) not in valid_values:
            return False
    
    # Проверяем уверенность
    confidence = result.get("уверенность")
    if not isinstance(confidence, (int, float)) or not (1 <= confidence <= 10):
        return False
    
    return True

def normalize_response(data: Dict) -> Dict:
    """Нормализация синонимов к стандартным терминам"""
    # Словарь синонимов
    synonyms = {
        "ракурс": {
            "крупный": "крупный план",
            "портрет": "крупный план",
            "средний": "средний план", 
            "общий": "общий план",
            "полный": "общий план"
        },
        "угол_съемки": {
            "прямой": "фронтальный",
            "анфас": "фронтальный",
            "сбоку": "боковой",
            "профиль": "боковой"
        }
    }
    
    normalized = data.copy()
    for field, field_synonyms in synonyms.items():
        if field in normalized:
            value = normalized[field].lower()
            for synonym, standard in field_synonyms.items():
                if synonym in value:
                    normalized[field] = standard
                    break
    
    return normalized

def get_default_analysis_result() -> Dict:
    """Значения по умолчанию при ошибке анализа"""
    return {
        "ракурс": "неопределено",
        "угол_съемки": "неопределено",
        "освещение": "неопределено",
        "поза": "неопределено",
        "уверенность": 1
    }

# ─── Основная логика анализа ─────────────────────────────────

def analyze_single_image(image_path: str, custom_prompt: str = None, model_name: str = None) -> Dict:
    """Полный анализ одного изображения"""
    logger.info(f"🔍 Анализ изображения: {os.path.basename(image_path)}")
    
    result = {
        "filename": os.path.basename(image_path),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "обработан": False,
        "модель_анализа": "ошибка"
    }
    
    # Технический анализ
    technical_params = get_image_technical_params(image_path)
    result.update(technical_params)
    
    # ИИ анализ через LM Studio
    ai_analysis = query_lm_studio(image_path, custom_prompt=custom_prompt, model_name=model_name)
    if ai_analysis:
        result.update(ai_analysis)
        result["модель_анализа"] = model_name or LM_STUDIO_CONFIG["models"][0]
        result["обработан"] = True
    else:
        # Fallback значения
        default_analysis = get_default_analysis_result()
        result.update(default_analysis)
        result["модель_анализа"] = "fallback"
        result["обработан"] = False
    
    return result

def save_checkpoint(results: List[Dict], checkpoint_file: str):
    """Сохранение промежуточных результатов"""
    try:
        df = pd.DataFrame(results)
        df.to_csv(checkpoint_file, index=False, encoding='utf-8')
        logger.info(f"Checkpoint сохранен: {checkpoint_file}")
    except Exception as e:
        logger.error(f"Ошибка сохранения checkpoint: {e}")

def load_checkpoint(checkpoint_file: str) -> List[str]:
    """Загрузка списка уже обработанных файлов"""
    try:
        if os.path.exists(checkpoint_file):
            df = pd.read_csv(checkpoint_file, encoding='utf-8')
            return df['filename'].tolist()
    except Exception as e:
        logger.error(f"Ошибка загрузки checkpoint: {e}")
    return []

def count_images_in_folder(folder_path: str, exclude_folders: list = None) -> dict:
    """
    Подсчитывает количество изображений в папке с детализацией по подпапкам
    """
    if not os.path.exists(folder_path):
        return {"total": 0, "details": "Папка не найдена"}
    
    exclude_folders = exclude_folders or []
    supported_formats = PROCESSING_CONFIG.get("supported_formats", [".jpg", ".jpeg", ".png", ".webp", ".jfif"])
    
    total_count = 0
    folder_details = {}
    
    for root, dirs, files in os.walk(folder_path):
        # Исключаем нежелательные папки
        dirs[:] = [d for d in dirs if d not in exclude_folders]
        
        # Считаем изображения в текущей папке
        folder_images = [f for f in files if any(f.lower().endswith(ext) for ext in supported_formats)]
        count = len(folder_images)
        
        if count > 0:
            relative_path = os.path.relpath(root, folder_path)
            if relative_path == ".":
                folder_details["основная"] = count
            else:
                folder_details[relative_path] = count
            total_count += count
    
    return {"total": total_count, "details": folder_details}


def get_quality_images_only(base_folder: str, large_folder: str = None) -> list:
    """
    Получает список только качественных изображений, исключая дубликаты и маленькие файлы
    """
    quality_files = []
    supported_formats = PROCESSING_CONFIG.get("supported_formats", [".jpg", ".jpeg", ".png", ".webp", ".jfif"])
    
    # Исключаемые папки
    excluded_folders = ["small", "duplicates"]
    
    # Обрабатываем основную папку
    for root, dirs, files in os.walk(base_folder):
        # Исключаем нежелательные папки
        dirs[:] = [d for d in dirs if d not in excluded_folders]
        
        for file in files:
            if any(file.lower().endswith(ext) for ext in supported_formats):
                quality_files.append(os.path.join(root, file))
    
    # Добавляем изображения из папки больших файлов, если она указана
    if large_folder and os.path.exists(large_folder):
        for root, dirs, files in os.walk(large_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in supported_formats):
                    large_file_path = os.path.join(root, file)
                    # Избегаем дубликатов
                    if large_file_path not in quality_files:
                        quality_files.append(large_file_path)
    
    return quality_files


def print_image_statistics(base_folder: str, large_folder: str = None, quality_only: bool = False):
    """
    Выводит статистику по количеству изображений в папках
    """
    print("\n" + "="*60)
    print("📊 СТАТИСТИКА ИЗОБРАЖЕНИЙ")
    print("="*60)
    
    # Статистика базовой папки
    exclude_folders = ["small", "duplicates"] if quality_only else []
    base_stats = count_images_in_folder(base_folder, exclude_folders)
    
    print(f"📁 Базовая папка: {base_folder}")
    if isinstance(base_stats["details"], dict):
        for subfolder, count in base_stats["details"].items():
            if subfolder == "основная":
                print(f"   • Основная папка: {count} изображений")
            else:
                print(f"   • {subfolder}: {count} изображений")
        print(f"   📈 Итого в базовой папке: {base_stats['total']} изображений")
    else:
        print(f"   ❌ {base_stats['details']}")
    
    # Статистика папки больших изображений
    if large_folder:
        print(f"\n📁 Папка больших изображений: {large_folder}")
        large_stats = count_images_in_folder(large_folder)
        if isinstance(large_stats["details"], dict):
            if large_stats["total"] > 0:
                for subfolder, count in large_stats["details"].items():
                    if subfolder == "основная":
                        print(f"   • Большие изображения: {count} файлов")
                    else:
                        print(f"   • {subfolder}: {count} файлов")
                print(f"   📈 Итого больших изображений: {large_stats['total']}")
            else:
                print("   📋 Папка пуста")
        else:
            print(f"   ❌ {large_stats['details']}")
    
    # Общая статистика
    total_images = base_stats['total'] + (large_stats['total'] if large_folder and isinstance(large_stats["details"], dict) else 0)
    
    if quality_only:
        print(f"\n🎯 РЕЖИМ КАЧЕСТВЕННЫХ ИЗОБРАЖЕНИЙ:")
        print(f"   • Исключены папки: small, duplicates")
        print(f"   • К анализу: {total_images} изображений")
    else:
        print(f"\n📋 ОБЩИЙ РЕЖИМ:")
        print(f"   • К анализу: {total_images} изображений")
    
    print("="*60)


def analyze_dataset(input_folder: str, output_csv: str = None, quality_only: bool = False, large_folder: str = None, 
                   custom_prompt: str = None, model_name: str = None, progress_callback = None) -> dict:
    """
    Пакетная обработка всех изображений в папке
    
    Args:
        input_folder: Основная папка с изображениями
        output_csv: Файл для сохранения результатов
        quality_only: Если True, анализирует только качественные изображения
        large_folder: Папка с большими изображениями (для quality_only режима)
        custom_prompt: Кастомный промпт для анализа
        model_name: Имя модели для использования
        progress_callback: Функция для обновления прогресса
    """
    if output_csv is None:
        output_csv = os.path.join(input_folder, "analysis_results.csv")
    
    checkpoint_file = output_csv.replace('.csv', '_checkpoint.csv')
    
    # Показываем статистику перед началом анализа
    print_image_statistics(input_folder, large_folder, quality_only)
    
    logger.info(f"Начинаем анализ папки: {input_folder}")
    logger.info(f"Результат будет сохранен в: {output_csv}")
    
    # Поиск изображений
    if quality_only:
        logger.info("🎯 Режим качественных изображений: исключаем small и duplicates")
        image_files = get_quality_images_only(input_folder, large_folder)
        logger.info(f"📁 Основная папка: {input_folder}")
        if large_folder:
            logger.info(f"📁 Папка больших изображений: {large_folder}")
    else:
        image_files = []
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in PROCESSING_CONFIG["supported_formats"]):
                    image_files.append(os.path.join(root, file))
    
    if not image_files:
        logger.warning("Изображения не найдены!")
        return output_csv
    
    logger.info(f"Найдено изображений: {len(image_files)}")
    
    # Загружаем checkpoint если есть
    processed_files = load_checkpoint(checkpoint_file)
    remaining_files = [f for f in image_files if os.path.basename(f) not in processed_files]
    
    if processed_files:
        logger.info(f"Продолжаем с checkpoint: осталось обработать {len(remaining_files)} файлов")
    
    # Обработка изображений
    all_results = []
    
    # Загружаем существующие результаты если есть
    if os.path.exists(checkpoint_file):
        try:
            existing_df = pd.read_csv(checkpoint_file, encoding='utf-8')
            all_results = existing_df.to_dict('records')
        except:
            pass
    
    # Обрабатываем оставшиеся файлы
    total_files = len(remaining_files)
    
    for i, image_path in enumerate(remaining_files):
        current_file = os.path.basename(image_path)
        
        # Обновляем прогресс через callback
        if progress_callback:
            progress_info = {
                'current_file': current_file,
                'progress': i + 1,
                'total': total_files
            }
            progress_callback(progress_info)
        
        try:
            # Используем кастомные параметры если указаны
            if custom_prompt or model_name:
                result = analyze_single_image(image_path, custom_prompt=custom_prompt, model_name=model_name)
            else:
                result = analyze_single_image(image_path)
            
            all_results.append(result)
            
            # Сохраняем checkpoint каждые N файлов
            if (i + 1) % PROCESSING_CONFIG["checkpoint_interval"] == 0:
                save_checkpoint(all_results, checkpoint_file)
            
        except Exception as e:
            logger.error(f"Ошибка обработки {image_path}: {e}")
            continue
    
    # Финальное сохранение
    try:
        df = pd.DataFrame(all_results)
        df.to_csv(output_csv, index=False, encoding='utf-8')
        logger.info(f"✅ Анализ завершен! Результаты сохранены: {output_csv}")
        
        # Удаляем checkpoint файл
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
        
        # Показываем статистику
        statistics = show_analysis_statistics(df)
        
        # Возвращаем результат в виде словаря
        return {
            "success": True,
            "output_file": output_csv,
            "total_images": len(all_results),
            "processed_images": len(df[df['обработан'] == True]),
            "statistics": statistics
        }
        
    except Exception as e:
        logger.error(f"Ошибка сохранения финального результата: {e}")
        return {
            "success": False,
            "message": f"Ошибка сохранения: {e}",
            "output_file": output_csv
        }

def show_analysis_statistics(df: pd.DataFrame):
    """Показ статистики по результатам анализа"""
    total = len(df)
    processed = len(df[df['обработан'] == True])
    
    print(f"\n📊 Статистика анализа:")
    print(f"Всего изображений: {total}")
    print(f"Успешно обработано: {processed} ({processed/total*100:.1f}%)")
    
    statistics = {}
    
    if processed > 0:
        print(f"\n📈 Распределение по характеристикам:")
        
        for column in ["ракурс", "угол_съемки", "освещение", "поза"]:
            if column in df.columns:
                distribution = df[column].value_counts()
                statistics[column] = dict(distribution)
                print(f"\n{column.capitalize()}:")
                for value, count in distribution.items():
                    if value != "неопределено":
                        print(f"  {value}: {count} ({count/total*100:.1f}%)")
    
    return statistics

# ─── Главная функция ─────────────────────────────────────────

def main():
    """Главная функция скрипта"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Анализ изображений актеров")
    parser.add_argument("input_folder", nargs="?", help="Папка с изображениями для анализа")
    parser.add_argument("-o", "--output", help="Путь к выходному CSV файлу")
    parser.add_argument("--check-api", action="store_true", help="Проверить доступность LM Studio")
    parser.add_argument("--config", action="store_true", help="Показать текущую конфигурацию")
    parser.add_argument("--auto", action="store_true", help="Использовать автоматические настройки из config.py")
    parser.add_argument("--actor", help="Выбрать актера для анализа")
    parser.add_argument("--from-json", action="store_true", help="Автоматически использовать последнего скачанного актера из last_actor.json")
    
    args = parser.parse_args()
    
    # Проверка API
    if args.check_api:
        if check_lm_studio_availability():
            print("✅ LM Studio доступен")
        else:
            print("❌ LM Studio недоступен. Убедитесь что сервер запущен на http://localhost:1234")
        return
    
    # Показать конфигурацию
    if args.config:
        if CONFIG_LOADED:
            print_config_info()
        else:
            print("❌ Файл config.py не найден. Используется базовая конфигурация.")
        return
    
    # Смена актера
    if args.actor:
        if CONFIG_LOADED:
            set_actor(args.actor)
            print(f"🎭 Выбран актер: {args.actor}")
        else:
            print("❌ Функция смены актера доступна только с config.py")
            return
    
    # Автоматический режим из JSON файла
    if args.from_json:
        if CONFIG_LOADED:
            json_paths = get_auto_paths_from_json()
            if json_paths:
                input_folder = json_paths["input_folder"]
                output_file = json_paths["output_csv"]
                
                print(f"🔄 Режим автоматического анализа из JSON")
                print(f"🎭 Актер: {json_paths['actor_name']}")
                print(f"📁 Основная папка: {input_folder}")
                print(f"📁 Папка больших изображений: {json_paths['large_folder']}")
                print(f"📊 Результат: {output_file}")
                print(f"⏰ Время скачивания: {json_paths['timestamp']}")
                
                if not os.path.exists(input_folder):
                    print(f"❌ Папка не найдена: {input_folder}")
                    return
                
                # Запуск анализа в режиме качественных изображений
                analyze_dataset(input_folder, output_file, quality_only=True, large_folder=json_paths['large_folder'])
                print(f"\n🎉 Готово! Результаты в файле: {output_file}")
                return
            else:
                print("❌ Файл last_actor.json не найден или поврежден")
                return
        else:
            print("❌ Функция --from-json доступна только с config.py")
            return
    
    # Автоматический режим с конфигурацией
    if args.auto and CONFIG_LOADED:
        paths = get_current_paths()
        input_folder = paths["input_folder"]
        output_file = paths["output_csv"]
        
        print(f"🤖 Автоматический режим")
        print(f"🎭 Актер: {ACTOR_NAME}")
        print(f"📁 Папка: {input_folder}")
        print(f"📊 Результат: {output_file}")
        
        if not os.path.exists(input_folder):
            print(f"❌ Папка не найдена: {input_folder}")
            return
        
        # Запуск анализа
        analyze_dataset(input_folder, output_file)
        print(f"\n🎉 Готово! Результаты в файле: {output_file}")
        return
    
    # Ручной режим
    if not args.input_folder:
        if CONFIG_LOADED:
            print("💡 Доступные команды:")
            print("  --auto          - автоматический анализ из конфигурации")
            print("  --from-json     - автоанализ последнего скачанного актера")
            print("  --config        - показать текущую конфигурацию") 
            print("  --actor 'Имя'   - выбрать актера")
            print("\n🎭 Доступные актеры:")
            for actor in list_available_actors():
                print(f"  - {actor}")
        else:
            print("❌ Укажите папку с изображениями для анализа")
        parser.print_help()
        return
    
    if not os.path.exists(args.input_folder):
        print(f"❌ Папка не найдена: {args.input_folder}")
        return
    
    # Запуск анализа
    output_file = analyze_dataset(args.input_folder, args.output)
    print(f"\n🎉 Готово! Результаты в файле: {output_file}")

if __name__ == "__main__":
    main()