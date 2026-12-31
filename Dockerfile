# The web app, running on the CPU. "Docker" in README.md explains how to start it.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/diffusion/src \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /diffusion

# CPU-only PyTorch, installed first so that requirements.txt doesn't pull the GPU version
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Installed before the code is copied, so that changing the code rebuilds in seconds.
# PYTHONPATH replaces the "-e ." line.
COPY requirements.txt .
RUN grep -v '^-e' requirements.txt > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

# .dockerignore lists what is copied. The model weights are not: artifacts/ is attached
# when the container starts.
COPY . .

# Run without root rights. The folders are open to all, so that --user works too.
RUN useradd --uid 1000 --create-home app \
    && mkdir -p artifacts logs \
    && chmod 777 artifacts logs
USER app

EXPOSE 5000

# One worker, because the countdown and the check results are kept in its memory.
# Generating images on a CPU can take minutes, hence the long timeout.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "900", "--no-control-socket", "app:app"]
