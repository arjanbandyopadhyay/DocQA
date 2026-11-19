FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080 DOCQA_DATA=/data
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY docqa ./docqa
COPY sample_docs ./sample_docs
RUN useradd -m app && mkdir -p /data && chown app /data
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/healthz'%os.environ['PORT'])"
CMD ["python", "-m", "docqa.server"]
