from app import app
from models import StepExecution

with app.app_context():
    steps = StepExecution.query.all()
    if steps:
        for step in steps:
            print(f'Step {step.step}: duration={step.execution_duration}s, cost=${step.cost}')
    else:
        print('В БД нет данных StepExecution')
