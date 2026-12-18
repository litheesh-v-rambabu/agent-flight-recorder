FROM python:3.13-slim
ARG EXTRAS=""
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AFR_DB=/data/flight_recorder.db
COPY pyproject.toml README.md LICENSE ./
COPY afr ./afr
RUN pip install --no-cache-dir ".${EXTRAS}"
VOLUME /data
EXPOSE 8000
CMD ["afr", "demo", "--host", "0.0.0.0", "--port", "8000"]
