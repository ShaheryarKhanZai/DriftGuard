import json
import random
from datetime import datetime, timedelta, timezone


from driftguard_mlops import baseline, make_sample_data
from driftguard_mlops.config import load_config
from driftguard_mlops.contracts import InterpreterOutput
from driftguard_mlops.data_validation import validate_records
from driftguard_mlops.evaluate import evaluate, run_golden, score_one
from driftguard_mlops.gates import decide
from driftguard_mlops.profile import build_profile, psi, tvd
from driftguard_mlops.prompting import build_messages, extract_json
from driftguard_mlops.splits import input_hash, read_jsonl, split_records

CFG = load_config()
GOLDEN = read_jsonl(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "golden" / "golden_cases.jsonl"))


def recs(n=400):
    return make_sample_data.make_records(n)


def test_output_contract_matches_backend_schema():
    from schemas.schemas import LLMInterpretation
    assert set(InterpreterOutput.model_fields) == set(LLMInterpretation.model_fields)
    assert set(InterpreterOutput.model_fields["drift_assessment"].annotation.model_fields) == set(LLMInterpretation.model_fields["drift_assessment"].annotation.model_fields)


def test_backend_interpreter_uses_the_training_prompt_format():
    from models.llms import drift_interpreter as di
    from driftguard_mlops.prompting import SYSTEM_PROMPT, compact
    assert di.FALLBACK_SYSTEM_PROMPT == SYSTEM_PROMPT
    sample = {"b": [1, {"z": 1, "a": "\u00e9"}], "a": None, "c": 1.5}
    assert di.compact(sample) == compact(sample)


def test_extract_json_handles_noise():
    assert extract_json('Sure! ```json\n{"a": {"b": "}"}}\n``` done') == {"a": {"b": "}"}}
    assert extract_json("no json here") is None
    assert extract_json('{"broken": ') is None
    assert extract_json('x {bad} {"ok": 1}') == {"ok": 1}


def test_prompt_roundtrip():
    m = build_messages({"a": 1}, {"b": 2})
    assert [x["role"] for x in m] == ["system", "user", "assistant"] and json.loads(m[1]["content"]) == {"a": 1}


def test_baseline_is_contract_valid_and_grounded():
    for r in recs(60):
        s = score_one(r["input"], baseline.interpret(r["input"]))
        assert s["contract_valid"] and s["severity_match"] and s["drift_flag_match"] and s.get("feature_grounding", 1) == 1 and s.get("number_grounding", 1) == 1


def test_evaluate_detects_hallucinations():
    inp = recs(1)[0]["input"]
    good = baseline.interpret(inp)
    bad = json.loads(json.dumps(good))
    bad["drift_assessment"]["severity"] = "critical" if inp["overall"]["severity"] != "critical" else "none"
    bad["findings"] = ["`ghost_feature` drifted by 87.31 points.", "Score 0.9999 observed."]
    s = score_one(inp, bad)
    assert not s["severity_match"] and s["feature_grounding"] == 0 and s["number_grounding"] == 0
    assert score_one(inp, {"overall_conclusion": "x"})["contract_valid"] is False
    assert score_one(inp, None)["json_valid"] is False


def test_evaluate_aggregates_and_slices():
    data = recs(100)
    preds = {r["id"]: {"parsed": baseline.interpret(r["input"]), "latency_s": 0.1} for r in data}
    m = evaluate(data, preds)
    assert m["severity_match_rate"] == 1.0 and set(m["by_dataset_type"]) == set(make_sample_data.DATASET_TYPES) and m["latency_p95_s"] == 0.1
    del preds[data[0]["id"]]                                  # a missing prediction counts as a failure
    assert evaluate(data, preds)["contract_valid_rate"] < 1.0


def test_golden_cases_pass_for_baseline_and_fail_for_wrong_model():
    preds = {g["id"]: {"parsed": baseline.interpret(g["input"])} for g in GOLDEN}
    assert run_golden(GOLDEN, preds)["all_passed"]
    wrong = json.loads(json.dumps(preds)); wrong["g-tab-high"]["parsed"]["drift_assessment"]["severity"] = "low"
    r = run_golden(GOLDEN, wrong)
    assert not r["all_passed"] and r["failures"][0]["id"] == "g-tab-high"


def test_data_validation_passes_clean_and_fails_noisy():
    ok = validate_records(recs(400), CFG)
    assert ok["passed"], ok["failed"]
    noisy = recs(400)
    for r in noisy[:60]:                                       # 15% label noise
        r["output"]["drift_assessment"]["severity"] = "critical" if r["input"]["overall"]["severity"] != "critical" else "none"
    bad = validate_records(noisy, CFG)
    assert not bad["passed"] and "label_consistency" in bad["failed"]
    assert "min_records" in validate_records(recs(50), CFG)["failed"]
    broken = recs(400); broken[0]["output"] = {"x": 1}
    assert "schema_valid_rate" not in validate_records(broken, CFG)["failed"]   # 1 of 400 is within tolerance
    for r in broken[:10]:
        r["output"] = {"x": 1}
    assert "schema_valid_rate" in validate_records(broken, CFG)["failed"]


def test_data_validation_flags_pii_duplicates_and_leakage():
    d = recs(400)
    d[0]["output"]["findings"].append("contact bob@example.com")
    d[1]["id"] = d[2]["id"]
    d[5]["input"] = json.loads(json.dumps(GOLDEN[0]["input"]))
    rep = validate_records(d, CFG, [input_hash(g["input"]) for g in GOLDEN])
    assert {"no_pii_patterns", "unique_ids"} <= set(rep["failed"]) and "golden_leakage" in rep["warnings"]


def test_split_is_deterministic_stable_and_excludes_golden():
    d = recs(500)
    a = split_records(d, 0.1, 0.1, 13)
    b = split_records(list(reversed(d)), 0.1, 0.1, 13)
    assert {r["id"] for r in a[2]} == {r["id"] for r in b[2]}                        # order independent
    bigger = split_records(d + make_sample_data.make_records(100, seed=2), 0.1, 0.1, 13)
    assert {r["id"] for r in a[2]} <= {r["id"] for r in bigger[2]}                   # test set only grows
    assert sum(len(x) for x in a[:3]) == 500
    d[0]["input"] = GOLDEN[0]["input"]
    *_, dropped = split_records(d, 0.1, 0.1, 13, [input_hash(GOLDEN[0]["input"])])
    assert dropped == 1


def _metrics(**kw):
    base = dict(contract_valid_rate=1.0, severity_match_rate=0.95, drift_flag_match_rate=0.99, grounded_feature_rate=1.0, numeric_grounding_rate=0.97, completeness_rate=0.95, latency_p95_s=3.0, by_dataset_type={})
    base.update(kw)
    return base


def test_gates_absolute_champion_baseline_and_golden():
    gold_ok = {"all_passed": True, "passed": 5, "total": 5}
    assert decide(_metrics(), CFG, gold_ok)["passed"]
    assert not decide(_metrics(severity_match_rate=0.5), CFG, gold_ok)["passed"]
    assert not decide(_metrics(latency_p95_s=60), CFG, gold_ok)["passed"]
    assert not decide(_metrics(), CFG, {"all_passed": False, "passed": 4, "total": 5})["passed"]
    champ = _metrics(severity_match_rate=0.99)
    d = decide(_metrics(severity_match_rate=0.95), CFG, gold_ok, champion=champ)          # 4 points worse than champion
    assert not d["passed"] and any("vs champion" in r for r in d["reasons"])
    assert decide(_metrics(severity_match_rate=0.98), CFG, gold_ok, champion=champ)["passed"]   # within 2-point tolerance... 0.99-0.02=0.97
    assert not decide(_metrics(severity_match_rate=0.93), CFG, gold_ok, baseline=_metrics(severity_match_rate=0.99))["passed"]
    sl = _metrics(by_dataset_type={"audio": {"n": 20, "severity_match_rate": 0.5, "contract_valid_rate": 1.0}})
    assert not decide(sl, CFG, gold_ok)["passed"]
    assert decide(_metrics(by_dataset_type={"audio": {"n": 2, "severity_match_rate": 0.0}}), CFG, gold_ok)["passed"]   # too few cases to judge


def test_profile_psi_and_tvd():
    rng = random.Random(0)
    ref = build_profile([{"dataset_type": "tabular", "overall": {"score": rng.random(), "severity": "low"}, "metrics": {}, "features": []} for _ in range(500)])
    edges = ref["numeric"]["overall.score"]["edges"]
    same = [rng.random() for _ in range(500)]
    shifted = [0.7 + 0.3 * rng.random() for _ in range(500)]
    assert psi(edges, same) < 0.1 and psi(edges, shifted) > 0.25
    assert tvd({"a": 10}, {"a": 10}) == 0 and tvd({"a": 10}, {"b": 10}) == 1


def test_monitor_triggers(tmp_path):
    from driftguard_mlops.monitor import check
    now = datetime.now(timezone.utc)

    def put(kind, i, **kw):
        p = tmp_path / kind / f"{i}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"created_at": (now - timedelta(days=1)).isoformat(), **kw}))
    assert check(str(tmp_path), None, CFG, now=now)["trigger"] is False
    for i in range(40):
        put("feedback", i, rating="down" if i < 20 else "up")
    r = check(str(tmp_path), None, CFG, now=now)
    assert r["trigger"] and r["reasons"][0].startswith("quality") and r["stats"]["thumbs_down_rate"] == 0.5
    for i in range(200):
        put("feedback", 100 + i, rating="up", corrected_interpretation={"x": 1})
    assert any(x.startswith("new_data") for x in check(str(tmp_path), None, CFG, now=now)["reasons"])
    assert check(str(tmp_path), None, CFG, last_run_at=now - timedelta(days=1), now=now).get("skipped")


def test_monitor_detects_input_drift(tmp_path):
    from driftguard_mlops.monitor import check
    ref = build_profile([r["input"] for r in make_sample_data.make_records(400)])
    now = datetime.now(timezone.utc)
    rng = random.Random(3)
    for i in range(120):
        inp = make_sample_data.make_input(rng, i)
        inp["overall"]["score"] = round(0.8 + 0.19 * rng.random(), 3)       # production inputs are far more severe than training
        (tmp_path / "interpretations").mkdir(exist_ok=True)
        (tmp_path / "interpretations" / f"{i}.json").write_text(json.dumps({"created_at": now.isoformat(), "llm_input": inp}))
    r = check(str(tmp_path), ref, CFG, now=now)
    assert r["trigger"] and any(x.startswith("input_drift") for x in r["reasons"]) and r["stats"]["psi"]["overall.score"] > 0.25
