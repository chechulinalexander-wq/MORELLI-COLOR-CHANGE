import os
import uuid
import shutil
import time
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
from config import Config
from models import db, Generation, Image, StepExecution, APIKey
from services.replicate_client import run_gemini_vision, run_nano_banana, download_image, run_gemini_flash_analysis, run_gemini_parallel_analysis
from datetime import datetime
from PIL import Image as PILImage

app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_generation_upload_dir(generation_id):
    """Получить директорию для загрузок конкретной генерации"""
    return os.path.join(app.config['UPLOAD_FOLDER'], generation_id)


def get_request_base_url():
    """
    Получить базовый URL текущего запроса для использования в API.
    На сервере это будет http://155.212.216.60, для localhost будет http://localhost:5000
    """
    # Используем request.host_url которая уже содержит http:// и хост
    return request.host_url.rstrip('/')


@app.before_request
def create_tables():
    db.create_all()


@app.route('/')
def index():
    """Главная страница - список генераций"""
    generations = Generation.query.order_by(Generation.created_at.desc()).all()
    return render_template('index.html', generations=generations)


@app.route('/generation/new', methods=['GET', 'POST'])
def generation_new():
    """Этап 1 - Создание новой генерации с загрузкой двух изображений"""
    if request.method == 'POST':
        generation_name = request.form.get('name', 'Generation')

        # Проверяем наличие файлов
        if 'ref_texture' not in request.files or 'target_object' not in request.files:
            return jsonify({'error': 'Требуются оба файла'}), 400

        ref_texture = request.files['ref_texture']
        target_object = request.files['target_object']

        if ref_texture.filename == '' or target_object.filename == '':
            return jsonify({'error': 'Файлы не выбраны'}), 400

        if not (allowed_file(ref_texture.filename) and allowed_file(target_object.filename)):
            return jsonify({'error': 'Недопустимый формат файла'}), 400

        # Создаем новую генерацию
        generation_id = str(uuid.uuid4())
        generation = Generation(id=generation_id, name=generation_name)
        db.session.add(generation)
        db.session.flush()

        # Создаем директорию для загрузок
        upload_dir = get_generation_upload_dir(generation_id)
        os.makedirs(upload_dir, exist_ok=True)

        # Сохраняем изображения
        ref_texture_filename = secure_filename(f"ref_texture_{uuid.uuid4().hex}.{ref_texture.filename.rsplit('.', 1)[1].lower()}")
        target_object_filename = secure_filename(f"target_object_{uuid.uuid4().hex}.{target_object.filename.rsplit('.', 1)[1].lower()}")

        ref_texture_path = os.path.join(upload_dir, ref_texture_filename)
        target_object_path = os.path.join(upload_dir, target_object_filename)

        ref_texture.save(ref_texture_path)
        target_object.save(target_object_path)

        # Даем права на чтение для nginx (www-data)
        os.chmod(ref_texture_path, 0o644)
        os.chmod(target_object_path, 0o644)

        # Сохраняем в БД относительные пути
        image1 = Image(
            id=str(uuid.uuid4()),
            generation_id=generation_id,
            type='ref_texture',
            file_path=f"uploads/{generation_id}/{ref_texture_filename}"
        )
        image2 = Image(
            id=str(uuid.uuid4()),
            generation_id=generation_id,
            type='target_object',
            file_path=f"uploads/{generation_id}/{target_object_filename}"
        )

        db.session.add(image1)
        db.session.add(image2)
        db.session.commit()

        return redirect(url_for('generation_detail', gen_id=generation_id))

    return render_template('generation_new.html')


@app.route('/generation/<gen_id>', methods=['GET', 'POST'])
def generation_detail(gen_id):
    """Деталь генерации - все этапы"""
    generation = Generation.query.get_or_404(gen_id)
    images = {img.type: img for img in generation.images}
    step_executions = {s.step: s for s in generation.step_executions}

    current_step = _get_current_step(generation)

    if request.method == 'POST':
        action = request.form.get('action')

        if action == 'step2_3':
            return _handle_step2_3_combined(generation, request)
        elif action == 'step4':
            return _handle_step4(generation, request)

    return render_template('generation_detail.html',
                         generation=generation,
                         images=images,
                         step_executions=step_executions,
                         current_step=current_step)


def _get_current_step(generation):
    """Определить текущий шаг"""
    images = {img.type for img in generation.images}

    step_executions = {s.step for s in generation.step_executions}

    # Если есть execution для шага 4 и final_result, значит завершено
    if 4 in step_executions and 'final_result' in images:
        return 5  # Завершено

    # Если есть execution для шага 4
    if 4 in step_executions:
        return 4

    # Если есть execution для шагов 2 и 3 (параллельные) и texture_mockup, переходим к шагу 4
    if 2 in step_executions and 3 in step_executions and 'texture_mockup' in images:
        return 4

    # Если есть execution для шагов 2 и 3 (но может не быть texture_mockup еще)
    if 2 in step_executions and 3 in step_executions:
        return 3

    # Если загружены оба изображения
    if 'ref_texture' in images and 'target_object' in images:
        return 2  # Переходим к объединённым шагам 2 и 3

    return 1


def _handle_step2_3_combined(generation, request):
    """Обработка объединённых Этапов 2 и 3 - анализ объекта и текстуры параллельно через OpenAI"""
    prompt_step2 = request.form.get('prompt_step2', '')
    prompt_step3 = request.form.get('prompt_step3', '')

    if not prompt_step2 or not prompt_step3:
        return jsonify({'error': 'Оба промпта не могут быть пустыми'}), 400

    images = {img.type: img for img in generation.images}

    target_object_rel_path = os.path.join('static', images['target_object'].file_path.replace('/', os.sep))
    target_object_path = os.path.join(os.getcwd(), target_object_rel_path)

    ref_texture_rel_path = os.path.join('static', images['ref_texture'].file_path.replace('/', os.sep))
    ref_texture_path = os.path.join(os.getcwd(), ref_texture_rel_path)

    try:
        start_time = time.time()

        # Получаем API токен
        from models import APIKey
        api_token = APIKey.get_key('replicate_token')
        if not api_token:
            api_token = os.getenv('REPLICATE_API_TOKEN')
        if not api_token:
            return jsonify({'error': 'REPLICATE_API_TOKEN не установлен'}), 400

        # Запускаем Gemini 2.5 Flash для анализа обоих изображений параллельно
        print("[step2_3] Запускаю параллельный анализ объекта и текстуры через Gemini 2.5 Flash...")
        base_url = get_request_base_url()
        object_description, texture_description, gemini_cost = run_gemini_parallel_analysis(
            prompt_step2, target_object_path, prompt_step3, ref_texture_path, api_token, base_url
        )
        print(f"[step2_3] Анализ завершён")
        print(f"[step2_3] Описание объекта: {object_description[:100]}...")
        print(f"[step2_3] Описание текстуры: {texture_description[:100]}...")

        # Запускаем nano-banana для генерации макета текстуры (формат 1:1)
        print("[step2_3] Генерирую макет текстуры через nano-banana (1:1)...")
        texture_prompt = f"Сгенерируй высокодетальный мокап текстуры на основе этого описания: {texture_description} и прикрепленной картинки. Мне нужен только мокап самой текстуры! Нив коем случае не рисуй сам объект (например ручку или замок)!"
        mockup_url, banana_cost = run_nano_banana(texture_prompt, [ref_texture_path], aspect_ratio='1:1', base_url=base_url)
        duration = time.time() - start_time

        # Загружаем результат
        upload_dir = get_generation_upload_dir(generation.id)
        texture_mockup_path = os.path.join(upload_dir, 'texture_mockup.png')

        print(f"[step2_3] Сохраняю макет текстуры в: {texture_mockup_path}")
        print(f"[step2_3] URL макета: {mockup_url}")

        if download_image(mockup_url, texture_mockup_path):
            os.chmod(texture_mockup_path, 0o644)
            print(f"[step2_3] Макет текстуры успешно сохранён")

            # Удаляем старые данные если они есть
            old_step4 = StepExecution.query.filter_by(generation_id=generation.id, step=4).first()
            if old_step4:
                db.session.delete(old_step4)

            old_final = Image.query.filter_by(generation_id=generation.id, type='final_result').first()
            if old_final:
                final_path = os.path.join(app.config['UPLOAD_FOLDER'], generation.id, 'final_result.png')
                if os.path.exists(final_path):
                    os.remove(final_path)
                db.session.delete(old_final)

            old_step2 = StepExecution.query.filter_by(generation_id=generation.id, step=2).first()
            if old_step2:
                db.session.delete(old_step2)

            old_step3 = StepExecution.query.filter_by(generation_id=generation.id, step=3).first()
            if old_step3:
                db.session.delete(old_step3)

            old_texture = Image.query.filter_by(generation_id=generation.id, type='texture_mockup').first()
            if old_texture:
                db.session.delete(old_texture)

            # Сохраняем новый макет текстуры
            image = Image(
                id=str(uuid.uuid4()),
                generation_id=generation.id,
                type='texture_mockup',
                file_path=f"uploads/{generation.id}/texture_mockup.png"
            )
            db.session.add(image)

            # Формируем промпт для шага 4
            step4_prompt = f"Замени текстуру на изображении 1 на текстуру с изображения 2! Сохрани положение, внешний вид детали, размер детали и ракурс камеры без изменений. Описание изображения 1: {object_description}, описание изображения 2: {texture_description}"

            # Сохраняем step2 execution (для логирования)
            step2_exec = StepExecution(
                id=str(uuid.uuid4()),
                generation_id=generation.id,
                step=2,
                input_prompt=prompt_step2,
                output_text=object_description,
                cost=gemini_cost / 2,  # Делим стоимость поровну между шагами
                execution_duration=duration / 2
            )
            db.session.add(step2_exec)

            # Сохраняем step3 execution с промптом для шага 4
            step3_exec = StepExecution(
                id=str(uuid.uuid4()),
                generation_id=generation.id,
                step=3,
                input_prompt=prompt_step3,
                output_text=texture_description,
                step4_prompt=step4_prompt,
                cost=gemini_cost / 2 + banana_cost,
                execution_duration=duration / 2
            )
            db.session.add(step3_exec)
            db.session.commit()

            print(f"[step2_3] Успешно сохранено")
            print(f"[step2_3] Step4 prompt: {step4_prompt}")

            return redirect(url_for('generation_detail', gen_id=generation.id))
        else:
            return jsonify({'error': 'Ошибка при загрузке изображения'}), 500

    except Exception as e:
        import traceback
        print(f"[step2_3] Error: {str(e)}")
        print(f"[step2_3] Traceback: {traceback.format_exc()}")
        db.session.rollback()
        return jsonify({'error': f'Ошибка генерации: {str(e)}'}), 500


def _handle_step4(generation, request):
    """Обработка Этапа 4 - замена текстуры на целевом изображении"""
    prompt_text = request.form.get('prompt_step4', '')

    if not prompt_text:
        return jsonify({'error': 'Промпт не может быть пустым'}), 400

    images = {img.type: img for img in generation.images}

    texture_mockup_rel_path = os.path.join('static', images['texture_mockup'].file_path.replace('/', os.sep))
    texture_mockup_path = os.path.join(os.getcwd(), texture_mockup_rel_path)

    target_object_rel_path = os.path.join('static', images['target_object'].file_path.replace('/', os.sep))
    target_object_path = os.path.join(os.getcwd(), target_object_rel_path)

    ref_texture_rel_path = os.path.join('static', images['ref_texture'].file_path.replace('/', os.sep))
    ref_texture_path = os.path.join(os.getcwd(), ref_texture_rel_path)

    try:
        start_time = time.time()
        print(f"[step4] texture_mockup_path: {texture_mockup_path}")
        print(f"[step4] target_object_path: {target_object_path}")
        print(f"[step4] Files exist: texture={os.path.exists(texture_mockup_path)}, target={os.path.exists(target_object_path)}")

        # Проверяем наличие файлов
        if not os.path.exists(texture_mockup_path):
            return jsonify({'error': f'Файл макета текстуры не найден: {texture_mockup_path}'}), 400
        if not os.path.exists(target_object_path):
            return jsonify({'error': f'Файл целевого объекта не найден: {target_object_path}'}), 400

        # Получаем API токен
        from models import APIKey
        api_token = APIKey.get_key('replicate_token')
        if not api_token:
            api_token = os.getenv('REPLICATE_API_TOKEN')
        if not api_token:
            return jsonify({'error': 'REPLICATE_API_TOKEN не установлен'}), 400

        # Получаем сохраненный промпт со шага 3 (он уже готов, не переформировываем)
        step3_exec = StepExecution.query.filter_by(generation_id=generation.id, step=3).first()

        if not step3_exec or not step3_exec.step4_prompt:
            return jsonify({'error': 'Промпт шага 4 не найден. Сначала выполните этапы 2-3'}), 400

        # Используем готовый промпт со шага 3 (или пользователь может его отредактировать)
        step4_prompt = prompt_text if prompt_text else step3_exec.step4_prompt

        print(f"[step4] Using prompt: {step4_prompt[:100]}...")

        # Запускаем nano-banana для замены текстуры
        # Передаём целевой объект (image 1) и макет текстуры (image 2) в правильном порядке
        base_url = get_request_base_url()
        result_url, banana_cost = run_nano_banana(
            step4_prompt,
            ref_texture_path=texture_mockup_path,
            target_object_path=target_object_path,
            base_url=base_url
        )
        duration = time.time() - start_time

        # Загружаем результат
        upload_dir = get_generation_upload_dir(generation.id)
        final_result_path = os.path.join(upload_dir, 'final_result.png')

        if download_image(result_url, final_result_path):
            os.chmod(final_result_path, 0o644)
            print(f"[step4] Final result saved: {final_result_path}")

            # Сохраняем в БД относительный путь
            image = Image(
                id=str(uuid.uuid4()),
                generation_id=generation.id,
                type='final_result',
                file_path=f"uploads/{generation.id}/final_result.png"
            )
            db.session.add(image)

            # Сохраняем execution для шага 4
            step_exec = StepExecution(
                id=str(uuid.uuid4()),
                generation_id=generation.id,
                step=4,
                input_prompt=step4_prompt,
                output_text="",
                cost=banana_cost,
                execution_duration=duration
            )
            db.session.add(step_exec)
            db.session.commit()

            print(f"[step4] Success! Final result saved to DB")
            return redirect(url_for('generation_detail', gen_id=generation.id))
        else:
            return jsonify({'error': 'Ошибка при загрузке изображения'}), 500

    except Exception as e:
        import traceback
        print(f"[step4] Error: {str(e)}")
        print(f"[step4] Traceback: {traceback.format_exc()}")
        db.session.rollback()
        return jsonify({'error': f'Ошибка генерации: {str(e)}'}), 500


@app.route('/generation/<gen_id>/status/step3', methods=['GET'])
def get_step3_status(gen_id):
    """Получить статус step3 и URL макета текстуры"""
    generation = Generation.query.get_or_404(gen_id)
    images = {img.type: img for img in generation.images}

    if 'texture_mockup' in images:
        # Получаем URL для изображения
        image_url = url_for('static', filename=images['texture_mockup'].file_path)
        return jsonify({'texture_mockup_url': image_url})
    else:
        return jsonify({'texture_mockup_url': None})


@app.route('/generation/<gen_id>/status/step4', methods=['GET'])
def get_step4_status(gen_id):
    """Получить статус step4 и URL финального результата"""
    generation = Generation.query.get_or_404(gen_id)
    images = {img.type: img for img in generation.images}

    if 'final_result' in images:
        # Получаем URL для изображения
        image_url = url_for('static', filename=images['final_result'].file_path)
        return jsonify({'final_result_url': image_url})
    else:
        return jsonify({'final_result_url': None})


@app.route('/image/<image_id>')
def get_image(image_id):
    """Получить изображение по ID"""
    image = Image.query.get_or_404(image_id)
    return image.file_path


@app.route('/generation/<gen_id>/delete', methods=['POST'])
def delete_generation(gen_id):
    """Удалить генерацию и все связанные файлы"""
    generation = Generation.query.get_or_404(gen_id)

    # Удаляем директорию с файлами
    upload_dir = get_generation_upload_dir(gen_id)
    if os.path.exists(upload_dir):
        shutil.rmtree(upload_dir)

    # Удаляем из БД
    db.session.delete(generation)
    db.session.commit()

    return redirect(url_for('index'))


@app.route('/settings', methods=['GET', 'POST'])
def settings():
    """Управление API ключами"""
    if request.method == 'POST':
        action = request.form.get('action')

        if action == 'save_replicate_key':
            replicate_token = request.form.get('replicate_token', '').strip()
            if replicate_token:
                APIKey.set_key('replicate_token', replicate_token)
                return jsonify({'success': True, 'message': 'Ключ Replicate API сохранен'}), 200
            else:
                return jsonify({'error': 'Ключ не может быть пустым'}), 400

    replicate_token = APIKey.get_key('replicate_token')
    has_token = replicate_token is not None

    return render_template('settings.html', has_token=has_token)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
