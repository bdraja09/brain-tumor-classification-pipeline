FROM python:3.11-slim
ARG IMAGE_VERSION=dev
ARG GIT_SHA=unknown
ARG BUILD_TIME=unknown
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
ENV DATA_DIR=/data
ENV IMAGE_VERSION=${IMAGE_VERSION} \
    GIT_SHA=${GIT_SHA} \
    BUILD_TIME=${BUILD_TIME}
VOLUME /data
HEALTHCHECK --interval=10s --timeout=3s --retries=3 --start-period=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8090/health')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8090"]
