FROM python:3.14-slim-bookworm
 
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_EXPORT_DIR=/app/model_export
 
COPY cartvista-mlops/requirements-serve.txt .
RUN pip install --no-cache-dir --no-compile -r requirements-serve.txt
 
COPY cartvista-mlops/model_export/ /app/model_export/
COPY cartvista-mlops/serve_churn_monitored.py .
 
EXPOSE 8000

CMD ["uvicorn", "serve_churn_monitored:app", "--host", "0.0.0.0", "--port", "8000"]