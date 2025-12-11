from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Generation(db.Model):
    __tablename__ = 'generation'

    id = db.Column(db.String(36), primary_key=True)
    name = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    images = db.relationship('Image', backref='generation', lazy=True, cascade='all, delete-orphan')
    step_executions = db.relationship('StepExecution', backref='generation', lazy=True, cascade='all, delete-orphan')


class Image(db.Model):
    __tablename__ = 'image'

    id = db.Column(db.String(36), primary_key=True)
    generation_id = db.Column(db.String(36), db.ForeignKey('generation.id'), nullable=False)
    type = db.Column(db.String(50), nullable=False)  # ref_texture, target_object, texture_mockup, final_result
    file_path = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class StepExecution(db.Model):
    __tablename__ = 'step_execution'

    id = db.Column(db.String(36), primary_key=True)
    generation_id = db.Column(db.String(36), db.ForeignKey('generation.id'), nullable=False)
    step = db.Column(db.Integer, nullable=False)  # 2 or 3
    input_prompt = db.Column(db.Text, nullable=False)
    output_text = db.Column(db.Text, nullable=True)
    step4_prompt = db.Column(db.Text, nullable=True)  # промпт для шага 4, генерируется на шаге 3
    cost = db.Column(db.Float, nullable=True)
    execution_duration = db.Column(db.Float, nullable=True)  # длительность в секундах
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class APIKey(db.Model):
    __tablename__ = 'api_key'

    id = db.Column(db.String(36), primary_key=True)
    key_name = db.Column(db.String(100), unique=True, nullable=False)  # e.g., 'replicate_token'
    key_value = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    @staticmethod
    def get_key(key_name):
        """Получить значение ключа по названию"""
        api_key = APIKey.query.filter_by(key_name=key_name).first()
        return api_key.key_value if api_key else None

    @staticmethod
    def set_key(key_name, key_value):
        """Установить или обновить ключ"""
        api_key = APIKey.query.filter_by(key_name=key_name).first()
        if api_key:
            api_key.key_value = key_value
            api_key.updated_at = datetime.utcnow()
        else:
            api_key = APIKey(id=str(__import__('uuid').uuid4()), key_name=key_name, key_value=key_value)
            db.session.add(api_key)
        db.session.commit()
        return api_key
