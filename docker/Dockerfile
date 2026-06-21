# Use a valid current version (3.13 or 3.14)
FROM python:3.13-slim

# Install uv by copying the binary (faster and cleaner than pip install)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Enable bytecode compilation for faster startup in 2026
ENV UV_COMPILE_BYTECODE=1

# Copy dependency files first to leverage layer caching
# Note: Paths must be relative to the build context, not the parent directory (..)
COPY pyproject.toml uv.lock ./

# Use RUN for build steps; CMD is only for the final container execution
# --frozen ensures the lockfile is not modified during build
RUN uv sync --frozen --no-install-project

# Copy application source code
COPY src/ ./src/

# Final sync to install the project itself
RUN uv sync --frozen

# Final command to start the server
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
