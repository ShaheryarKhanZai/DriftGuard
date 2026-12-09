"""SageMaker Pipeline for continuous training (CT) of the interpreter model.

ValidateData -> SplitData -> Train -> Evaluate -> gates pass? -> RegisterModel (PendingManualApproval)
If the gates fail the pipeline ends in a Fail step and nothing is registered.

Usage:
  python -m driftguard_mlops.sagemaker_pipeline upsert --role-arn R --bucket B --image-uri I --train-image-uri T --serving-image-uri S
  python -m driftguard_mlops.sagemaker_pipeline start  --name driftguard-interpreter-ct --param DataS3Uri=s3://...
  python -m driftguard_mlops.sagemaker_pipeline wait   --execution-arn ARN
Requires the SageMaker Python SDK v2 (requirements-pipeline.txt).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

SM_ENTRY = str(Path(__file__).resolve().parents[1] / "sm_entry.py")
PIPELINE_NAME = "driftguard-interpreter-ct"
PROC = "/opt/ml/processing"


def build_pipeline(session, role: str, image_uri: str, train_image_uri: str, serving_image_uri: str, bucket: str, name: str = PIPELINE_NAME,
                   registry_group: str = "driftguard-interpreter"):
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput
    from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.conditions import ConditionEquals
    from sagemaker.workflow.execution_variables import ExecutionVariables
    from sagemaker.workflow.fail_step import FailStep
    from sagemaker.workflow.functions import Join, JsonGet
    from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    data_uri = ParameterString("DataS3Uri", default_value=f"s3://{bucket}/ct/datasets/latest/")
    base_model = ParameterString("BaseModelId", default_value="Qwen/Qwen2.5-1.5B-Instruct")
    epochs = ParameterInteger("Epochs", default_value=3)
    lr = ParameterFloat("LearningRate", default_value=0.0002)
    train_type = ParameterString("TrainInstanceType", default_value="ml.g5.2xlarge")
    git_sha = ParameterString("GitSha", default_value="unknown")
    params = [data_uri, base_model, epochs, lr, train_type, git_sha]

    def run_dir(name: str):
        """Every execution writes to its own S3 folder, so runs never overwrite each other."""
        return Join(on="/", values=[f"s3://{bucket}/ct/runs", ExecutionVariables.PIPELINE_EXECUTION_ID, name])

    def processor(img: str, itype: str, prefix: str) -> ScriptProcessor:
        return ScriptProcessor(image_uri=img, command=["python"], role=role, instance_count=1, instance_type=itype, base_job_name=prefix,
                               sagemaker_session=session, max_runtime_in_seconds=6 * 3600, env={"AWS_REGION": session.boto_region_name, "PIPELINE_CONFIG": "/opt/program/config/pipeline.yaml"})

    validate = ProcessingStep(
        name="ValidateData",
        step_args=processor(image_uri, "ml.m5.large", "dg-validate").run(
            code=SM_ENTRY, inputs=[ProcessingInput(source=data_uri, destination=f"{PROC}/input/data")],
            outputs=[ProcessingOutput(output_name="validation", source=f"{PROC}/output/validation", destination=run_dir("validation"))],
            arguments=["validate-data", "--data", f"{PROC}/input/data", "--out-dir", f"{PROC}/output/validation"]))

    split = ProcessingStep(
        name="SplitData", depends_on=[validate],
        step_args=processor(image_uri, "ml.m5.large", "dg-split").run(
            code=SM_ENTRY, inputs=[ProcessingInput(source=data_uri, destination=f"{PROC}/input/data")],
            outputs=[ProcessingOutput(output_name="splits", source=f"{PROC}/output/splits", destination=run_dir("splits"))],
            arguments=["split", "--data", f"{PROC}/input/data", "--out-dir", f"{PROC}/output/splits"]))
    splits_uri = split.properties.ProcessingOutputConfig.Outputs["splits"].S3Output.S3Uri

    estimator = Estimator(image_uri=train_image_uri, role=role, instance_count=1, instance_type=train_type, output_path=f"s3://{bucket}/ct/models",
                          sagemaker_session=session, max_run=8 * 3600, base_job_name="dg-train",
                          hyperparameters={"base_model_id": base_model, "epochs": epochs, "learning_rate": lr},
                          environment={"PIPELINE_CONFIG": "/opt/program/config/pipeline.yaml", "HF_HOME": "/opt/ml/model/.hf_cache_unused"})
    train = TrainingStep(name="Train", step_args=estimator.fit(inputs={"train": TrainingInput(s3_data=splits_uri, content_type="application/jsonl"),
                                                                       "validation": TrainingInput(s3_data=splits_uri, content_type="application/jsonl")}))

    report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    evaluate = ProcessingStep(
        name="Evaluate", property_files=[report],
        step_args=processor(train_image_uri, "ml.g5.2xlarge", "dg-eval").run(
            code=SM_ENTRY,
            inputs=[ProcessingInput(source=train.properties.ModelArtifacts.S3ModelArtifacts, destination=f"{PROC}/model"),
                    ProcessingInput(source=splits_uri, destination=f"{PROC}/test")],
            outputs=[ProcessingOutput(output_name="evaluation", source=f"{PROC}/evaluation", destination=run_dir("evaluation"))],
            arguments=["eval-model", "--test", f"{PROC}/test/test.jsonl", "--model-dir", f"{PROC}/model", "--out-dir", f"{PROC}/evaluation", "--registry", "sagemaker"]))
    eval_uri = evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri

    register = ProcessingStep(
        name="RegisterModel",
        step_args=processor(image_uri, "ml.m5.large", "dg-register").run(
            code=SM_ENTRY, inputs=[ProcessingInput(source=eval_uri, destination=f"{PROC}/evaluation")],
            arguments=["register", "--evaluation", f"{PROC}/evaluation/evaluation.json", "--model-uri", train.properties.ModelArtifacts.S3ModelArtifacts,
                       "--registry", "sagemaker", "--inference-image", serving_image_uri, "--metrics-s3-uri", Join(on="/", values=[eval_uri, "metrics.json"]),
                       "--git-sha", git_sha]))

    fail = FailStep(name="ModelFailedGates", error_message="Candidate model did not pass the validation gates. See evaluation.json in the Evaluate step output.")
    gate = ConditionStep(name="PassedGates?", conditions=[ConditionEquals(left=JsonGet(step_name=evaluate.name, property_file=report, json_path="gate.passed_int"), right=1)],
                         if_steps=[register], else_steps=[fail])
    return Pipeline(name=name, parameters=params, steps=[validate, split, train, evaluate, gate], sagemaker_session=session)


def _session(region: str, bucket: str):
    import boto3
    from sagemaker.workflow.pipeline_context import PipelineSession
    return PipelineSession(boto_session=boto3.Session(region_name=region), default_bucket=bucket)


def start(name: str, region: str, params: Optional[Dict[str, str]] = None) -> str:
    import boto3
    sm = boto3.client("sagemaker", region_name=region)
    kw = {"PipelineName": name, "PipelineExecutionDisplayName": f"ct-{time.strftime('%Y%m%d-%H%M%S')}"}
    if params:
        kw["PipelineParameters"] = [{"Name": k, "Value": str(v)} for k, v in params.items()]
    return sm.start_pipeline_execution(**kw)["PipelineExecutionArn"]


def wait(execution_arn: str, region: str, timeout_s: int = 6 * 3600, poll_s: int = 60) -> Dict:
    import boto3
    sm = boto3.client("sagemaker", region_name=region)
    t0 = time.time()
    while True:
        d = sm.describe_pipeline_execution(PipelineExecutionArn=execution_arn)
        if d["PipelineExecutionStatus"] in ("Succeeded", "Failed", "Stopped"):
            steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn)["PipelineExecutionSteps"]
            return {"status": d["PipelineExecutionStatus"], "failure_reason": d.get("FailureReason"),
                    "steps": {s["StepName"]: s["StepStatus"] for s in steps}}
        if time.time() - t0 > timeout_s:
            return {"status": "TimedOut", "steps": {}}
        time.sleep(poll_s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("upsert", "definition"):
        p = sub.add_parser(c)
        p.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1")); p.add_argument("--role-arn", required=True); p.add_argument("--bucket", required=True)
        p.add_argument("--image-uri", required=True); p.add_argument("--train-image-uri"); p.add_argument("--serving-image-uri", required=True); p.add_argument("--name", default=PIPELINE_NAME)
    p = sub.add_parser("start"); p.add_argument("--name", default=PIPELINE_NAME); p.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1")); p.add_argument("--param", action="append", default=[])
    p = sub.add_parser("wait"); p.add_argument("--tolerate-gate-failure", action="store_true", help="a candidate rejected by the gates is a normal outcome, not an error")
    p.add_argument("--execution-arn", required=True); p.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1")); p.add_argument("--timeout-s", type=int, default=6 * 3600)
    a = ap.parse_args(argv)

    if a.cmd in ("upsert", "definition"):
        pl = build_pipeline(_session(a.region, a.bucket), a.role_arn, a.image_uri, a.train_image_uri or a.image_uri, a.serving_image_uri, a.bucket, a.name)
        if a.cmd == "definition":
            print(pl.definition())
        else:
            pl.upsert(role_arn=a.role_arn, tags=[{"Key": "project", "Value": "driftguard"}, {"Key": "managed-by", "Value": "github-actions"}])
            print(f"upserted pipeline {a.name}")
        return 0
    if a.cmd == "start":
        arn = start(a.name, a.region, dict(x.split("=", 1) for x in a.param))
        print(arn)
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"execution_arn={arn}\n")
        return 0
    res = wait(a.execution_arn, a.region, a.timeout_s)
    print(json.dumps(res, indent=2))
    rejected = res["status"] == "Failed" and res["steps"].get("ModelFailedGates") in ("Succeeded", "Failed")
    registered = res["steps"].get("RegisterModel") == "Succeeded"
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"status={res['status']}\nregistered={'true' if registered else 'false'}\nrejected={'true' if rejected else 'false'}\n")
    if res["status"] == "Succeeded" or (a.tolerate_gate_failure and rejected):
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
