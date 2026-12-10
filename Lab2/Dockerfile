FROM python:3.14-slim-bookworm
 
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
 
# Build from Lab2 to include the scorer and exported model.
COPY requirements-inference.txt .
RUN pip install --no-cache-dir --no-compile -r requirements-inference.txt
 
COPY cartvista-mlops/model_export/ /app/model_export/
COPY score_batch.py .
 
ENTRYPOINT ["python", "score_batch.py"]