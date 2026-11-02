# Container for the Streamlit app (full containerisation for reproducibility).
# Build:  docker build -t hmda-app .
# Run:    docker run -p 8501:8501 hmda-app   ->  open http://localhost:8501
FROM python:3.14-slim

WORKDIR /project

# install the exact package versions from the uv lock file (exported to requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app code, saved model and the processed sample (the raw 3 GB files are not needed by the app)
COPY app/ app/
COPY models/ models/
COPY data/processed/ data/processed/

EXPOSE 8501
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
