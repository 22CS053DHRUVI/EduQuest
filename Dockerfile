FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV APP_MODE=demo APP_HOST=0.0.0.0 APP_PORT=7860 ALLOW_UPLOADS=false
EXPOSE 7860
CMD ["python", "app.py"]
