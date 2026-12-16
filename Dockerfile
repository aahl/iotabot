FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install third-party dependencies first for better Docker layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install the iotabot package
COPY README.md ./
COPY iotabot ./iotabot
RUN uv sync --frozen --no-dev && mkdir -p /root/.config/iotabot/plugins /root/.local/share/iotabot

EXPOSE 18780

CMD ["iotabot", "serve"]
