FROM python:3.11-slim
ARG IMAGE_VERSION=dev
ARG GIT_SHA=unknown
ARG BUILD_TIME=unknown

ENV PYTHONUNBUFFERED=1
ENV IMAGE_VERSION=${IMAGE_VERSION} \
    GIT_SHA=${GIT_SHA} \
    BUILD_TIME=${BUILD_TIME}

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

EXPOSE 8002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
