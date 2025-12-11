import replicate
import os
from typing import Optional
import requests
from pathlib import Path
import base64
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import concurrent.futures

# API keys should be set in environment variables or .env file
# IMGBB_API_KEY = os.getenv('IMGBB_API_KEY')
# GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

def run_gemini_flash_analysis(prompt: str, image_path: str, api_token: Optional[str] = None, base_url: Optional[str] = None) -> tuple[str, float]:
    """
    Запускает google/gemini-2.5-flash для анализа изображения с промптом через Replicate.
    Возвращает (описание, стоимость)
    """
    if not api_token:
        api_token = os.getenv('REPLICATE_API_TOKEN')
    if not api_token:
        raise ValueError("REPLICATE_API_TOKEN не установлен в переменной окружения")

    os.environ['REPLICATE_API_TOKEN'] = api_token

    # Подготавливаем изображение
    image_url = _prepare_image_input(image_path, base_url)

    inputs = {
        'prompt': prompt,
        'images': [image_url]
    }

    try:
        print(f"[gemini-flash] Отправляю запрос для анализа изображения...")
        print(f"[gemini-flash] Prompt: {prompt[:100]}...")
        print(f"[gemini-flash] Image URL: {image_url[:80]}...")

        # Используем replicate.run() для синхронного выполнения
        output = replicate.run(
            "google/gemini-2.5-flash:ae2e439e03512d7acac57e81a7a08cdd70f2a35ce46e6de628cc1f3bbcdbea6e",
            input=inputs
        )

        print(f"[gemini-flash] Output type: {type(output)}")

        # Парсим результат
        if isinstance(output, str):
            result_text = output
        elif hasattr(output, '__iter__') and not isinstance(output, str):
            # Это может быть список или итератор
            result_text = "".join(str(item) for item in output)
        else:
            result_text = str(output)

        print(f"[gemini-flash] Result: {result_text[:100]}...")

        # Стоимость не доступна в replicate.run()
        cost = 0.0

        return result_text, cost

    except Exception as e:
        print(f"[gemini-flash] Error: {str(e)}")
        raise RuntimeError(f"Ошибка при вызове Gemini 2.5 Flash API: {str(e)}")


def run_gemini_parallel_analysis(prompt_step2: str, target_object_path: str, prompt_step3: str, ref_texture_path: str, api_token: Optional[str] = None, base_url: Optional[str] = None) -> tuple[str, str, float]:
    """
    Запускает google/gemini-2.5-flash для анализа целевого объекта и текстуры параллельно.
    Возвращает (описание_объекта, описание_текстуры, общая_стоимость)
    """
    if not api_token:
        api_token = os.getenv('REPLICATE_API_TOKEN')

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_object = executor.submit(run_gemini_flash_analysis, prompt_step2, target_object_path, api_token, base_url)
        future_texture = executor.submit(run_gemini_flash_analysis, prompt_step3, ref_texture_path, api_token, base_url)

        object_desc, object_cost = future_object.result()
        texture_desc, texture_cost = future_texture.result()

        total_cost = object_cost + texture_cost
        return object_desc, texture_desc, total_cost


def run_openai_vision_analysis(prompt: str, image_path: str) -> tuple[str, float]:
    """
    Запускает OpenAI GPT-4V для анализа изображения с промптом.
    Возвращает (описание, стоимость)
    """
    import base64

    url = "https://api.openai.com/v1/chat/completions"

    # Кодируем изображение в base64
    with open(image_path, 'rb') as f:
        image_data = base64.standard_b64encode(f.read()).decode('utf-8')

    # Определяем тип контента по расширению
    ext = os.path.splitext(image_path)[1].lower()
    mime_type = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp'
    }.get(ext, 'image/jpeg')

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENAI_API_KEY}"
    }

    payload = {
        "model": "gpt-4-turbo",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_data}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        "max_tokens": 1024
    }

    try:
        print(f"[openai-vision] Отправляю запрос к OpenAI API...")
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        response.raise_for_status()

        result = response.json()
        print(f"[openai-vision] Response: {result}")

        if 'choices' in result and len(result['choices']) > 0:
            content = result['choices'][0]['message']['content']
            cost = 0.0  # TODO: Вычислить стоимость на основе usage

            if 'usage' in result:
                usage = result['usage']
                prompt_tokens = usage.get('prompt_tokens', 0)
                completion_tokens = usage.get('completion_tokens', 0)
                # GPT-4 Turbo: $0.01 за 1K prompt токенов, $0.03 за 1K completion токенов
                cost = (prompt_tokens * 0.01 + completion_tokens * 0.03) / 1000

            print(f"[openai-vision] Result: {content}")
            print(f"[openai-vision] Cost: ${cost:.6f}")

            return content, cost

        raise RuntimeError(f"Неудалось получить ответ от OpenAI API: {result}")

    except Exception as e:
        print(f"[openai-vision] Error: {str(e)}")
        raise RuntimeError(f"Ошибка при вызове OpenAI Vision API: {str(e)}")


def run_gemini_vision(prompt: str, image_path: str) -> tuple[str, float]:
    """
    Запускает google/gemini-3-pro для анализа изображения с промптом.
    Возвращает (описание, стоимость)
    """
    from models import APIKey

    api_token = APIKey.get_key('replicate_token')
    if not api_token:
        api_token = os.getenv('REPLICATE_API_TOKEN')
    if not api_token:
        raise ValueError("REPLICATE_API_TOKEN не установлен в базе данных и переменной окружения")

    # Set the token as environment variable for replicate client
    os.environ['REPLICATE_API_TOKEN'] = api_token

    # Подготавливаем изображение
    image_input = _prepare_image_input(image_path)

    inputs = {
        'prompt': prompt,
        'images': [image_input],
        'temperature': 1,
        'top_p': 0.95,
        'thinking_level': 'low',
        'max_output_tokens': 65535
    }

    try:
        # Use replicate.run() for simpler synchronous execution
        output = replicate.run(
            "google/gemini-3-pro:6c727b6aa9d5663b515ff4d6d36520213d9991d5078adeafce44e6e49ed6f6ac",
            input=inputs
        )

        # Output может быть итератором (streaming), списком или строкой
        if hasattr(output, '__iter__') and not isinstance(output, (str, bytes)):
            result_text = "".join(str(item) for item in output)
        else:
            result_text = str(output)

        # Cost extraction is not available in replicate.run()
        cost = 0.0

        return result_text, cost

    except Exception as e:
        raise RuntimeError(f"Ошибка при вызове Gemini API: {str(e)}")


def run_gemini_image_generation(prompt: str, ref_texture_path: Optional[str] = None, target_object_path: Optional[str] = None) -> tuple[str, float]:
    """
    Запускает Google Gemini Image Generation API для замены текстуры.
    Возвращает (URL результата, стоимость)
    """
    import requests
    import base64

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro-image-preview:generateContent"

    # Подготавливаем части запроса
    parts = [{"text": prompt}]

    # Добавляем изображения если они есть
    if target_object_path:
        target_data = _image_to_base64(target_object_path)
        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": target_data
            }
        })

    if ref_texture_path:
        texture_data = _image_to_base64(ref_texture_path)
        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": texture_data
            }
        })

    payload = {
        "contents": [{
            "parts": parts
        }]
    }

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    max_retries = 3
    last_error = None

    for attempt in range(max_retries):
        try:
            print(f"[gemini-image] Sending request to Google API (attempt {attempt + 1}/{max_retries})...")
            response = requests.post(url, json=payload, headers=headers, timeout=60)

            if response.status_code == 429:
                wait_time = (2 ** attempt) * 5
                print(f"[gemini-image] Rate limited, waiting {wait_time}s before retry...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            result = response.json()
            print(f"[gemini-image] Response: {result}")

            # Извлекаем URL из ответа
            if 'candidates' in result and len(result['candidates']) > 0:
                content = result['candidates'][0].get('content', {})
                if 'parts' in content and len(content['parts']) > 0:
                    result_url = content['parts'][0].get('uri', '')
                    if result_url:
                        print(f"[gemini-image] Result URL: {result_url}")
                        return result_url, 0.0

            raise RuntimeError(f"Неудалось получить URL из ответа Gemini API: {result}")

        except requests.exceptions.RequestException as e:
            last_error = e
            print(f"[gemini-image] Request error: {str(e)}")
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 5
                print(f"[gemini-image] Retrying in {wait_time}s...")
                time.sleep(wait_time)
        except Exception as e:
            last_error = e
            print(f"[gemini-image] Error: {str(e)}")
            raise RuntimeError(f"Ошибка при вызове Gemini Image API: {str(e)}")

    if last_error:
        raise RuntimeError(f"Ошибка при запросе к Gemini Image API после {max_retries} попыток: {str(last_error)}")


def _image_to_base64(image_path: str) -> str:
    """
    Конвертирует изображение в base64 для отправки в API.
    """
    if image_path.startswith('http'):
        # Если это URL, загружаем и конвертируем
        response = requests.get(image_path, timeout=30)
        return base64.standard_b64encode(response.content).decode('utf-8')
    else:
        # Если это локальный файл
        with open(image_path, 'rb') as f:
            return base64.standard_b64encode(f.read()).decode('utf-8')


def run_nano_banana(prompt: str, image_paths: Optional[list[str]] = None, ref_texture_path: Optional[str] = None, target_object_path: Optional[str] = None, output_width: Optional[int] = None, output_height: Optional[int] = None, aspect_ratio: Optional[str] = None, api_token: Optional[str] = None, base_url: Optional[str] = None) -> tuple[str, float]:
    """
    Запускает google/nano-banana для генерации изображения.
    Возвращает (URL результата, стоимость)
    """
    import json
    from datetime import datetime

    if not api_token:
        api_token = os.getenv('REPLICATE_API_TOKEN')
    if not api_token:
        raise ValueError("REPLICATE_API_TOKEN не установлен в переменной окружения")

    # Set the token as environment variable for replicate.run()
    os.environ['REPLICATE_API_TOKEN'] = api_token

    inputs = {
        'prompt': prompt,
        'output_format': 'png'
    }

    # Если переданы отдельные параметры для шага 4 (замена текстуры)
    # Порядок важен: [целевой объект, эталонная текстура]
    if ref_texture_path and target_object_path:
        image_urls = [
            _prepare_image_input(target_object_path, base_url),
            _prepare_image_input(ref_texture_path, base_url)
        ]
        inputs['image_input'] = image_urls
        inputs['aspect_ratio'] = aspect_ratio if aspect_ratio else 'match_input_image'
        print(f"[nano-banana] Step 4 mode: target_object + ref_texture")
    # Если есть список изображений (для шага 3 - генерация макета текстуры)
    elif image_paths:
        image_inputs = []
        for img_path in image_paths:
            image_inputs.append(_prepare_image_input(img_path, base_url))
        inputs['image_input'] = image_inputs
        inputs['aspect_ratio'] = aspect_ratio if aspect_ratio else 'match_input_image'
        print(f"[nano-banana] Step 3 mode: generating texture mockup (aspect_ratio: {inputs['aspect_ratio']})")

    try:
        print(f"[nano-banana] Input keys: {inputs.keys()}")
        print(f"[nano-banana] Prompt length: {len(inputs.get('prompt', ''))}")
        if 'image_input' in inputs:
            print(f"[nano-banana] Image input count: {len(inputs['image_input'])}")

        # Сохраняем JSON запроса в log
        log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'log')
        os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'nano_banana_request_{timestamp}.json')

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(inputs, f, ensure_ascii=False, indent=2)

        print(f"[nano-banana] Request saved to {log_file}")

        # Логируем входные параметры в более читаемом формате
        print(f"[nano-banana] Input params:")
        for key, value in inputs.items():
            if key == 'image_input' and isinstance(value, list):
                print(f"  {key}: {len(value)} images - {value[:100] if len(str(value)) > 100 else value}")
            else:
                print(f"  {key}: {value}")

        # Use replicate.run() for simpler synchronous execution
        output = replicate.run(
            "google/nano-banana:d05a591283da31be3eea28d5634ef9e26989b351718b6489bd308426ebd0a3e8",
            input=inputs
        )

        print(f"[nano-banana] Output type: {type(output)}, Output: {output}")

        # Получаем URL из output
        result_url = None

        # Если output имеет метод .url() (File объект от Replicate)
        if hasattr(output, 'url'):
            try:
                result_url = output.url()
                print(f"[nano-banana] Got URL from output.url(): {result_url}")
            except Exception as e:
                print(f"[nano-banana] Error calling .url(): {str(e)}")

        # Если output - это список или итератор
        if not result_url and hasattr(output, '__iter__') and not isinstance(output, str):
            try:
                output_list = list(output)
                if output_list and len(output_list) > 0:
                    first_item = output_list[0]
                    # Проверяем есть ли метод .url() у первого элемента
                    if hasattr(first_item, 'url'):
                        result_url = first_item.url()
                    else:
                        result_url = str(first_item)
            except:
                pass

        # Если это просто строка с URL
        if not result_url and isinstance(output, str):
            result_url = output

        # Последняя попытка - преобразовать в строку
        if not result_url:
            result_url = str(output)

        print(f"[nano-banana] Result URL: {result_url}")

        # Cost extraction is not available in replicate.run()
        cost = 0.0

        return result_url, cost

    except Exception as e:
        print(f"[nano-banana] Error: {str(e)}")
        raise RuntimeError(f"Ошибка при вызове nano-banana API: {str(e)}")


def _get_image_url(image_path: str, base_url: Optional[str] = None) -> str:
    """
    Преобразует локальный путь в доступный URL для Replicate API.
    Если base_url не передан, использует локальный сервер.
    """
    # Если уже URL, возвращаем как есть
    if image_path.startswith('http'):
        return image_path

    # Если локальный путь, преобразуем в URL
    # Предполагаем, что файл находится в static/ директории
    if 'static' in image_path:
        relative_path = image_path.split('static')[-1]
        # Убираем первый слэш если есть
        relative_path = relative_path.lstrip(os.sep).replace(os.sep, '/')

        if not base_url:
            # Используем localhost для локального тестирования
            base_url = 'http://localhost:5000'

        url = f"{base_url}/static/{relative_path}"
        print(f"[get-image-url] Преобразовал {image_path} -> {url}")
        return url

    raise ValueError(f"Неподдерживаемый формат пути: {image_path}")


def _save_image_locally(image_path: str) -> str:
    """
    Сохраняет локальное изображение на сервер и возвращает URL для Replicate API.
    """
    if image_path.startswith('http'):
        # Если это URL, загружаем и сохраняем локально
        try:
            from PIL import Image as PILImage
            from io import BytesIO

            response = requests.get(image_path, timeout=30)
            response.raise_for_status()

            # Создаём директорию для временных файлов
            temp_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'temp')
            os.makedirs(temp_dir, exist_ok=True)

            # Генерируем имя файла
            import uuid
            filename = f"image_{uuid.uuid4().hex[:8]}.png"
            save_path = os.path.join(temp_dir, filename)

            # Загружаем и конвертируем
            img = PILImage.open(BytesIO(response.content))
            if img.mode in ('RGBA', 'LA', 'P'):
                img.save(save_path, 'PNG')
            else:
                img_rgb = img.convert('RGB')
                img_rgb.save(save_path, 'PNG')

            print(f"[save-locally] Загружено и сохранено: {save_path}")
            # Возвращаем URL вместо пути
            return _get_image_url(save_path)
        except Exception as e:
            print(f"[save-locally] Ошибка при загрузке URL: {str(e)}")
            raise

    if not os.path.exists(image_path):
        raise ValueError(f"Файл не найден: {image_path}")

    # Возвращаем URL вместо локального пути
    return _get_image_url(image_path)


def _prepare_image_input(image_path: str, base_url: Optional[str] = None) -> str:
    """
    Подготавливает изображение для отправки на Replicate API.
    Преобразует локальные пути в доступные URL.
    """
    if image_path.startswith('http'):
        return image_path

    saved_path = _save_image_locally(image_path)
    # Если base_url передан, обновляем URL с правильным базовым адресом
    if base_url and 'localhost' in saved_path:
        saved_path = saved_path.replace('http://localhost:5000', base_url)

    return saved_path


def download_image(url: str, save_path: str) -> bool:
    """
    Загружает изображение по URL и сохраняет локально.
    Всегда конвертирует в PNG для консистентности.
    """
    try:
        from PIL import Image as PILImage
        from io import BytesIO

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        # Создаем директорию если её нет
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Открываем изображение и конвертируем в PNG
        img = PILImage.open(BytesIO(response.content))
        # Если у изображения есть альфа-канал, сохраняем его, иначе конвертируем RGB
        if img.mode in ('RGBA', 'LA', 'P'):
            img.save(save_path, 'PNG')
        else:
            img_rgb = img.convert('RGB')
            img_rgb.save(save_path, 'PNG')

        print(f"[download_image] Загружено и сохранено как PNG: {save_path}")
        return True
    except Exception as e:
        print(f"Ошибка при загрузке изображения: {str(e)}")
        return False
