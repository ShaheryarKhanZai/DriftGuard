# Inference image (SageMaker real-time endpoint). Build context: the mlops/ directory.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/program MODEL_DIR=/opt/ml/model
WORKDIR /opt/program
COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt "fastapi>=0.110" "uvicorn[standard]>=0.29"
COPY driftguard_mlops ./driftguard_mlops
COPY config ./config
COPY serving ./serving
RUN chmod +x /opt/program/serving/serve && ln -s /opt/program/serving/serve /usr/local/bin/serve
EXPOSE 8080
ENTRYPOINT ["/opt/program/serving/serve"]
