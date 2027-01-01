FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2
COPY pyproject.toml .
COPY app app
COPY scripts scripts
COPY eval eval
RUN pip install '.[models]'
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
