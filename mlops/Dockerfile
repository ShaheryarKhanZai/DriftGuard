# Training / processing image for the CT pipeline (also used for batch evaluation). SageMaker runs: docker run <image> train
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/program PIPELINE_CONFIG=/opt/program/config/pipeline.yaml
WORKDIR /opt/program
COPY requirements.txt requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt
COPY driftguard_mlops ./driftguard_mlops
COPY config ./config
COPY golden ./golden
COPY sm_entry.py ./
ENTRYPOINT ["python", "-m", "driftguard_mlops.cli"]
