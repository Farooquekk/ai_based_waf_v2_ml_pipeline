FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy all project modules and model weights
COPY . .

# Ensure log directory exists
RUN mkdir -p logs models

# Expose Proxy (8000), Target Mock App (5000), and SOC Dashboard (8501)
EXPOSE 8000 5000 8501

# Default entrypoint
CMD ["python", "07_proxy/01_aiwaf_reverse_proxy.py", "--port", "8000", "--target", "http://target_app:5000"]