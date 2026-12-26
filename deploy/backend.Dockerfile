# Backend (FastAPI + modely), sestavuje se z kořene projektu.
FROM python:3.12-slim
WORKDIR /app
# torch jen pro CPU (bez CUDA knihoven je obraz o několik GB menší)
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "numpy>=1.26" "fastapi>=0.110" "uvicorn>=0.29" "transformers>=5.27,<6" "safetensors>=0.8"
RUN useradd --no-create-home --uid 10001 app
# Od nejstálejších souborů po nejčastěji měněné, ať se při nasazení nekopíruje všechno znovu.
# checkpoints/robeczech a data/processed/test.txt nejsou v gitu, na server je nahraje deploy.sh --models.
COPY checkpoints/robeczech checkpoints/robeczech
COPY data/processed/test.txt data/processed/test.txt
COPY data/domains/zpravodajstvi.txt data/domains/prednasky.txt data/domains/
COPY data/ood data/ood
COPY checkpoints/bilstm_mix3.pt checkpoints/transformer_mix3.pt checkpoints/dictionary_mix.json.gz \
     checkpoints/lexicon.json.gz checkpoints/bigram_lm.npz checkpoints/
COPY experiments/results/metrics.json experiments/results/finetune.json experiments/results/
COPY src src
COPY app app
USER app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --start-interval=2s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/models', timeout=4)"
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
