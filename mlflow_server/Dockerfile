FROM python:3.11-slim
RUN pip install --no-cache-dir mlflow==3.17.1
WORKDIR /mlflow
ENV PYTHONUNBUFFERED=1
EXPOSE 5000
CMD ["mlflow", "server", "--backend-store-uri", "sqlite:///mlflow.db", "--host", "0.0.0.0", "--port", "5000", "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:*"]