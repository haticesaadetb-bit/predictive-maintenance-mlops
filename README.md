# Kestirimci Bakim (Predictive Maintenance) - Uctan Uca MLOps Projesi

AI4I 2020 veri seti ile makine ariza riskini tahmin eden uctan uca MLOps projesi.

## Mimari

- **MLflow**: deney takibi ve Model Registry (port 5000)
- **FastAPI**: `@champion` modelini yukleyip `/predict` servisi sunar (port 8000)
- **Streamlit**: kullanici arayuzu (port 8501)
- **Docker Compose**: uc servisi tek komutla baslatir

## Klasor yapisi

- `src/train.py`: veriyi hazirlar, iki Random Forest modelini egitir, MLflow'a kaydeder (v1 @champion, v2 @challenger)
- `api/`: FastAPI uygulamasi ve Dockerfile
- `frontend/`: Streamlit arayuzu ve Dockerfile
- `mlflow_server/`: MLflow sunucusu Dockerfile
- `data/raw/ai4i2020.csv`: veri seti

## Calistirma (Windows PowerShell, sadece Docker Desktop gerekir)

1. MLflow'u baslat:
   `docker compose up -d mlflow`
2. Modeli egit ve Registry'ye kaydet (Python 3.11 ve `pip install mlflow scikit-learn pandas numpy skops` gerekir):
   `python src\train.py`
3. Tum sistemi baslat:
   `docker compose up -d --build`
4. Adresler:
   - Arayuz: http://localhost:8501
   - API (Swagger): http://localhost:8000/docs
   - MLflow: http://localhost:5000
5. Durdurmak icin: `docker compose down`

## Not

`mlflow.db` ve `mlartifacts/` Git'e dahil degildir. Model kayitlari `src/train.py` ile yeniden uretilir.