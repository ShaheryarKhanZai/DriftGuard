import json

from driftguard_mlops import baseline, make_sample_data
from driftguard_mlops.build_dataset import feedback_to_records, main, merge
from driftguard_mlops.splits import read_jsonl, write_jsonl


def fb_record(i, rating="up", corrected=None, with_input=True, break_it=False):
    inp = make_sample_data.make_input(__import__("random").Random(i), i)
    interp = baseline.interpret(inp)
    if break_it:
        interp["drift_assessment"]["severity"] = "critical" if inp["overall"]["severity"] != "critical" else "none"
    r = {"job_id": f"j{i}", "rating": rating, "interpretation": interp, "corrected_interpretation": corrected, "created_at": "2026-01-01T00:00:00+00:00"}
    if with_input:
        r["llm_input"] = inp
    return r


def test_only_corrected_feedback_is_used_by_default():
    good = baseline.interpret(make_sample_data.make_input(__import__("random").Random(1), 1))
    recs = feedback_to_records([fb_record(1, "down", corrected=good), fb_record(2, "up"), fb_record(3, "down", corrected=good, with_input=False)])
    assert [r["id"] for r in recs] == ["fb-j1"] and recs[0]["source"] == "feedback-corrected"


def test_approved_feedback_needs_to_pass_checks():
    recs = feedback_to_records([fb_record(2, "up"), fb_record(4, "up", break_it=True)], include_approved=True)
    assert [r["id"] for r in recs] == ["fb-j2"] and recs[0]["source"] == "feedback-approved"


def test_merge_prefers_curated_then_corrected():
    inp = make_sample_data.make_input(__import__("random").Random(9), 9)
    mk = lambda src, sev: {"id": src, "input": inp, "output": {"tag": sev}, "source": src}
    out = merge([mk("curated", "c")], [mk("feedback-approved", "a"), mk("feedback-corrected", "f")])
    assert len(out) == 1 and out[0]["source"] == "curated"
    out = merge([], [mk("feedback-approved", "a"), mk("feedback-corrected", "f")])
    assert out[0]["source"] == "feedback-corrected"


def test_cli_builds_file(tmp_path):
    (tmp_path / "curated").mkdir(); (tmp_path / "feedback" / "feedback").mkdir(parents=True)
    write_jsonl(str(tmp_path / "curated" / "c.jsonl"), make_sample_data.make_records(30))
    good = baseline.interpret(make_sample_data.make_input(__import__("random").Random(77), 77))
    (tmp_path / "feedback" / "feedback" / "a.json").write_text(json.dumps(fb_record(77, "down", corrected=good)))
    assert main(["--curated", str(tmp_path / "curated"), "--feedback", str(tmp_path / "feedback"), "--out", str(tmp_path / "d.jsonl")]) == 0
    rows = read_jsonl(str(tmp_path / "d.jsonl"))
    assert len(rows) == 31 and {r["source"] for r in rows} == {"synthetic", "feedback-corrected"}
