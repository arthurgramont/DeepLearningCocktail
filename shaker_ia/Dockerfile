FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shaker_ia/app_cocktail.py .
COPY shaker_ia/frontend/ ./frontend/

EXPOSE 8000

CMD ["uvicorn", "app_cocktail:app", "--host", "0.0.0.0", "--port", "8000"]