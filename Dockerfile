FROM python:3.10.13

WORKDIR /diffusion

# CPU-only PyTorch, installed first so that requirements.txt doesn't pull the GPU version
RUN pip install --upgrade pip && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY . .
RUN pip install -r requirements.txt

EXPOSE 5000

# Generating images on a CPU can take minutes, hence the long timeout
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--threads", "4", "--timeout", "900", "app:app"]
