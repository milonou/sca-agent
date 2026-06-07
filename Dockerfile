FROM python:3.11-slim

WORKDIR /app

# System dependencies for scipy, h5py, matplotlib, cryptography
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libhdf5-dev \
    libffi-dev \
    libssl-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
# BuildKit cache mount keeps downloaded wheels between builds — much faster rebuilds
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Copy project files
COPY . .

# Create I/O folder structure
RUN mkdir -p io/inputs/datasets io/inputs/attacks io/inputs/features io/inputs/models io/outputs/reports

# Streamlit port
EXPOSE 8501

# Run Streamlit UI
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
