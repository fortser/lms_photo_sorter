#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Графический интерфейс для анализа изображений актеров
Позволяет выбрать папку, модель и настроить параметры анализа
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
import threading
import os
import sys
import json
from datetime import datetime
import queue

# Импортируем функции из основного скрипта анализа
try:
    from image_analyzer import analyze_dataset, setup_logging
    from config import (
        LM_STUDIO_CONFIG, ANALYSIS_PROMPT, 
        get_auto_paths_from_json, load_last_actor_from_json
    )
    ANALYZER_AVAILABLE = True
except ImportError:
    ANALYZER_AVAILABLE = False
    # Заглушки если основной скрипт недоступен
    def analyze_dataset(*args, **kwargs):
        return {"success": False, "message": "Скрипт анализа недоступен"}
    
    def setup_logging(*args, **kwargs):
        pass
    
    LM_STUDIO_CONFIG = {
        "base_url": "http://localhost:1234/v1",
        "timeout": 30,
        "max_retries": 3,
        "models": ["qwen_qwen2.5-vl-7b-instruct", "llava-v1.5-7b", "amoral-gemma3-12b-vision"]
    }
    ANALYSIS_PROMPT = """Верни ТОЛЬКО JSON-объект без лишнего текста. Ключи строго такие:
- "ракурс": "крупный план" | "средний план" | "общий план"
- "угол_съемки": "фронтальный" | "боковой" | "снизу" | "сверху"
- "освещение": "естественное" | "искусственное"
- "поза": "стоит" | "сидит" | "лежит" | "неопределено"
- "уверенность": целое 1–10"""


class ImageAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎭 Анализатор изображений актеров")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        # Очередь для обмена сообщениями между потоками
        self.message_queue = queue.Queue()
        
        # Переменные
        self.input_folder = tk.StringVar()
        self.selected_model = tk.StringVar()
        self.custom_prompt = tk.StringVar()
        self.output_csv = tk.StringVar()
        self.is_analyzing = False
        
        # Переменные для прогресса
        self.start_time = None
        self.total_images = 0
        self.current_image = ""
        self.progress_value = 0
        
        # Загружаем последние настройки
        self.load_default_settings()
        
        self.setup_ui()
        self.check_message_queue()
    
    def load_default_settings(self):
        """Загружаем настройки по умолчанию"""
        try:
            # Пытаемся загрузить последнюю папку из JSON
            if ANALYZER_AVAILABLE:
                paths = get_auto_paths_from_json()
                if paths and os.path.exists(paths['base_folder']):
                    self.input_folder.set(paths['base_folder'])
                else:
                    self.input_folder.set("")
            else:
                self.input_folder.set("")
        except:
            self.input_folder.set("")
        
        # Модель по умолчанию
        if LM_STUDIO_CONFIG.get('models'):
            self.selected_model.set(LM_STUDIO_CONFIG['models'][0])
        else:
            self.selected_model.set("qwen_qwen2.5-vl-7b-instruct")
        
        # Промпт по умолчанию
        self.custom_prompt.set(ANALYSIS_PROMPT)
        
        # Выходной файл
        self.output_csv.set("")
    
    def setup_ui(self):
        """Настройка интерфейса"""
        # Главный фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настройка весов для растягивания
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(6, weight=1)
        
        # Заголовок
        title_label = ttk.Label(main_frame, text="🎭 Анализатор изображений актеров", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Папка с изображениями
        ttk.Label(main_frame, text="📁 Папка с изображениями:").grid(row=1, column=0, sticky=tk.W, pady=5)
        folder_frame = ttk.Frame(main_frame)
        folder_frame.grid(row=1, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        folder_frame.columnconfigure(0, weight=1)
        
        folder_entry = ttk.Entry(folder_frame, textvariable=self.input_folder, width=50)
        folder_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        browse_btn = ttk.Button(folder_frame, text="📂 Обзор", command=self.browse_folder)
        browse_btn.grid(row=0, column=1)
        
        # Модель для анализа
        ttk.Label(main_frame, text="🤖 Модель:").grid(row=2, column=0, sticky=tk.W, pady=5)
        model_combo = ttk.Combobox(main_frame, textvariable=self.selected_model, 
                                  values=LM_STUDIO_CONFIG.get('models', []), width=40)
        model_combo.grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # Выходной CSV файл
        ttk.Label(main_frame, text="📊 Выходной файл:").grid(row=3, column=0, sticky=tk.W, pady=5)
        csv_frame = ttk.Frame(main_frame)
        csv_frame.grid(row=3, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        csv_frame.columnconfigure(0, weight=1)
        
        csv_entry = ttk.Entry(csv_frame, textvariable=self.output_csv, width=50)
        csv_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        auto_csv_btn = ttk.Button(csv_frame, text="🔄 Авто", command=self.auto_generate_csv_name)
        auto_csv_btn.grid(row=0, column=1)
        
        # Промпт для анализа
        ttk.Label(main_frame, text="💬 Промпт для анализа:").grid(row=4, column=0, sticky=tk.W, pady=5)
        prompt_text = scrolledtext.ScrolledText(main_frame, height=8, width=70)
        prompt_text.grid(row=4, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        prompt_text.insert(tk.END, self.custom_prompt.get())
        self.prompt_text = prompt_text
        
        # Кнопки управления
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, columnspan=3, pady=20)
        
        self.start_btn = ttk.Button(button_frame, text="🚀 Начать анализ", 
                                   command=self.start_analysis, style="Accent.TButton")
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = ttk.Button(button_frame, text="⏹️ Остановить", 
                                  command=self.stop_analysis, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_btn = ttk.Button(button_frame, text="🗑️ Очистить лог", 
                                   command=self.clear_log)
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Прогресс
        progress_frame = ttk.Frame(main_frame)
        progress_frame.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        progress_frame.columnconfigure(0, weight=1)
        
        self.progress_var = tk.StringVar(value="Готов к анализу")
        progress_label = ttk.Label(progress_frame, textvariable=self.progress_var)
        progress_label.grid(row=0, column=0, sticky=tk.W)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate', length=400)
        self.progress_bar.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        # Лог
        log_frame = ttk.LabelFrame(main_frame, text="📝 Лог анализа", padding="5")
        log_frame.grid(row=7, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=15, width=80)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Статус
        self.status_var = tk.StringVar(value="✅ Готов к работе")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, 
                                font=("Arial", 10, "bold"))
        status_label.grid(row=8, column=0, columnspan=3, pady=5)
        
        # Начальное сообщение
        self.log("🎭 Анализатор изображений актеров запущен")
        if not ANALYZER_AVAILABLE:
            self.log("⚠️ Внимание: основной скрипт анализа недоступен")
        else:
            self.log("✅ Все модули загружены успешно")
    
    def browse_folder(self):
        """Выбор папки с изображениями"""
        folder = filedialog.askdirectory(title="Выберите папку с изображениями")
        if folder:
            self.input_folder.set(folder)
            self.auto_generate_csv_name()
            self.log(f"📁 Выбрана папка: {folder}")
    
    def auto_generate_csv_name(self):
        """Автоматическая генерация имени выходного файла"""
        folder = self.input_folder.get()
        if folder:
            folder_name = os.path.basename(folder)
            if folder_name.endswith('_images'):
                actor_name = folder_name[:-7]  # Убираем '_images'
            else:
                actor_name = folder_name
            
            csv_name = f"{actor_name}_analysis.csv"
            self.output_csv.set(csv_name)
            self.log(f"📊 Автоматически сгенерировано имя: {csv_name}")
    
    def start_analysis(self):
        """Запуск анализа"""
        if self.is_analyzing:
            return
        
        # Проверяем параметры
        input_folder = self.input_folder.get().strip()
        if not input_folder:
            messagebox.showerror("Ошибка", "Выберите папку с изображениями")
            return
        
        if not os.path.exists(input_folder):
            messagebox.showerror("Ошибка", "Указанная папка не существует")
            return
        
        output_csv = self.output_csv.get().strip()
        if not output_csv:
            messagebox.showerror("Ошибка", "Укажите имя выходного файла")
            return
        
        # Получаем промпт из текстового поля
        custom_prompt = self.prompt_text.get(1.0, tk.END).strip()
        if not custom_prompt:
            messagebox.showerror("Ошибка", "Введите промпт для анализа")
            return
        
        # Обновляем интерфейс
        self.is_analyzing = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.progress_bar['value'] = 0
        self.start_time = datetime.now()
        
        # Запускаем анализ в отдельном потоке
        self.analysis_thread = threading.Thread(
            target=self.analysis_worker,
            args=(input_folder, output_csv, custom_prompt)
        )
        self.analysis_thread.daemon = True
        self.analysis_thread.start()
        
        self.log(f"🚀 Начинаем анализ папки: {input_folder}")
        self.log(f"📊 Результат будет сохранен в: {output_csv}")
        self.log(f"🤖 Используется модель: {self.selected_model.get()}")
    
    def stop_analysis(self):
        """Остановка анализа"""
        if self.is_analyzing:
            self.is_analyzing = False
            self.log("⏹️ Остановка анализа...")
            self.status_var.set("⏸️ Анализ остановлен")
    
    def analysis_worker(self, input_folder, output_csv, custom_prompt):
        """Рабочий поток для анализа"""
        try:
            # Подготавливаем параметры для анализа
            analysis_params = {
                'input_folder': input_folder,
                'output_csv': output_csv,
                'custom_prompt': custom_prompt,
                'model_name': self.selected_model.get(),
                'progress_callback': self.update_progress
            }
            
            # Запускаем анализ
            result = analyze_dataset(**analysis_params)
            
            # Отправляем результат в основной поток
            self.message_queue.put({
                'type': 'analysis_complete',
                'result': result
            })
            
        except Exception as e:
            self.message_queue.put({
                'type': 'analysis_error',
                'error': str(e)
            })
    
    def update_progress(self, progress_info):
        """Обновление прогресса анализа"""
        self.message_queue.put({
            'type': 'progress_update',
            'progress': progress_info
        })
    
    def check_message_queue(self):
        """Проверка очереди сообщений"""
        try:
            while True:
                message = self.message_queue.get_nowait()
                
                if message['type'] == 'progress_update':
                    self.update_progress_display(message['progress'])
                elif message['type'] == 'analysis_complete':
                    self.handle_analysis_complete(message['result'])
                elif message['type'] == 'analysis_error':
                    self.handle_analysis_error(message['error'])
                
        except queue.Empty:
            pass
        
        # Проверяем снова через 100мс
        self.root.after(100, self.check_message_queue)
    
    def update_progress_display(self, progress_info):
        """Обновление отображения прогресса"""
        if 'current_file' in progress_info:
            self.current_image = progress_info['current_file']
        
        if 'progress' in progress_info:
            self.progress_value = progress_info['progress']
            self.progress_bar['value'] = self.progress_value
        
        if 'total' in progress_info:
            self.total_images = progress_info['total']
        
        # Обновляем текст прогресса
        if self.total_images > 0:
            progress_text = f"Анализ: {self.progress_value}/{self.total_images} - {self.current_image}"
        else:
            progress_text = f"Анализ: {self.current_image}"
        
        self.progress_var.set(progress_text)
        
        # Обновляем время
        if self.start_time:
            elapsed = datetime.now() - self.start_time
            elapsed_str = str(elapsed).split('.')[0]  # Убираем микросекунды
            self.status_var.set(f"⏱️ Прошло времени: {elapsed_str}")
    
    def handle_analysis_complete(self, result):
        """Обработка завершения анализа"""
        self.is_analyzing = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        
        if result.get('success'):
            self.log("✅ Анализ завершен успешно!")
            self.log(f"📊 Результаты сохранены в: {result.get('output_file', 'неизвестно')}")
            
            # Показываем статистику
            if 'statistics' in result:
                stats = result['statistics']
                self.log("📈 Статистика анализа:")
                for category, values in stats.items():
                    self.log(f"  {category}:")
                    for value, count in values.items():
                        self.log(f"    {value}: {count}")
            
            self.status_var.set("✅ Анализ завершен")
            messagebox.showinfo("Готово", "Анализ изображений завершен успешно!")
        else:
            self.log(f"❌ Ошибка анализа: {result.get('message', 'неизвестная ошибка')}")
            self.status_var.set("❌ Анализ завершен с ошибкой")
            messagebox.showerror("Ошибка", f"Анализ завершен с ошибкой:\n{result.get('message', 'неизвестная ошибка')}")
    
    def handle_analysis_error(self, error):
        """Обработка ошибки анализа"""
        self.is_analyzing = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        
        self.log(f"❌ Критическая ошибка: {error}")
        self.status_var.set("❌ Ошибка анализа")
        messagebox.showerror("Ошибка", f"Критическая ошибка:\n{error}")
    
    def log(self, message):
        """Добавление сообщения в лог"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
        
        # Ограничиваем размер лога
        lines = self.log_text.get(1.0, tk.END).split('\n')
        if len(lines) > 1000:
            self.log_text.delete(1.0, f"{len(lines) - 500}.0")
    
    def clear_log(self):
        """Очистка лога"""
        self.log_text.delete(1.0, tk.END)
        self.log("🗑️ Лог очищен")


def main():
    """Главная функция"""
    root = tk.Tk()
    app = ImageAnalyzerGUI(root)
    
    # Центрируем окно
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()


if __name__ == "__main__":
    main() 