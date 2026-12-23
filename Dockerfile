FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/mnemograph/*.py src/mnemograph/
COPY src/mnemograph/static/ src/mnemograph/static/
ARG WITH_MODEL=0
RUN pip install --no-cache-dir ".[api,mcp]" && \
    if [ "$WITH_MODEL" = 1 ]; then \
      pip install --no-cache-dir torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir ".[model]"; \
    fi && \
    useradd --create-home mnemo && mkdir /data && chown mnemo /data
USER mnemo
ENV HF_HUB_OFFLINE=1 HF_HUB_CACHE=/models
VOLUME ["/data"]
ENTRYPOINT ["mnemograph", "--db", "/data/memory.db"]
CMD ["serve", "--host", "0.0.0.0"]
