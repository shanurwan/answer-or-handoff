FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY aoh/ aoh/
# data/corpus.jsonl is built locally (python -m aoh.fetch ... && python -m aoh.parse) and mounted at run time
RUN useradd -u 10001 app
USER app
EXPOSE 8000
CMD ["uvicorn", "aoh.api:app", "--host", "0.0.0.0", "--port", "8000"]
