import json
import sys
from pathlib import Path

from core import metrics
from core.metrics import write_timings
from core.pipeline import RunStats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_run  # noqa: E402


def test_latency_report_pools_runs_and_drops_warmup(tmp_path):
    import latency_report

    metrics._judges_seen.clear()  # fresh "process"
    for i in range(2):
        st = RunStats(detector_ms=[500.0] + [10.0 + i] * 9)  # first frames are slow warm-up
        st.add_timings({"clip": 300.0})                       # first judge call = warm-up
        st.add_timings({"clip": 20.0})
        run = tmp_path / f"clip{i}"
        run.mkdir()
        write_timings(st, run / "timings.json", "batch")
    (tmp_path / "batch_summary.json").write_text(json.dumps([{"alert_delay_s": 2.5}, {"alert_delay_s": None}]))
    pooled, dropped, modes = latency_report.collect([tmp_path])
    assert modes == {"batch"}
    assert len(pooled["detector"]) == 2 * (10 - 5) and max(pooled["detector"]) < 100
    assert pooled["clip"] == [20.0, 300.0, 20.0] and dropped["clip"] == 1  # only the process's first call
    assert pooled["alert_delay_s"] == [2.5]
    assert latency_report.pct([1, 2, 3, 4, 100], 50) == 3


def test_first_positive_start():

    entry = {"segments": [{"start_s": 0.0, "end_s": 2.0, "label": "negative"},
                          {"start_s": 3.4, "end_s": -1, "label": "positive"},
                          {"start_s": 2.1, "end_s": 3.0, "label": "positive"}]}
    assert batch_run.first_positive_start(entry) == 2.1
    assert batch_run.first_positive_start({"segments": [{"start_s": 0, "end_s": -1, "label": "negative"}]}) is None


def test_wilson_interval_is_wide_for_few_clips():
    assert metrics.wilson_interval(0, 0) is None
    low, high = metrics.wilson_interval(5, 5)
    assert 0.5 < low < 0.6 and high == 1.0  # 5/5 still allows a recall of about 57%
    assert metrics.wilson_interval(50, 100) == (0.404, 0.596)


def test_false_alerts_respect_positive_and_uncertain_segments():
    entry = {"segments": [{"start_s": 10, "end_s": 20, "label": "positive"}, {"start_s": 40, "end_s": 45, "label": "uncertain"},
                          {"start_s": 0, "end_s": 9, "label": "negative"}]}
    assert metrics.is_false_alert(5, entry)
    assert not metrics.is_false_alert(12, entry)
    assert not metrics.is_false_alert(24, entry)  # within the grace after the segment
    assert metrics.is_false_alert(30, entry)
    assert not metrics.is_false_alert(44, entry)
    assert not metrics.is_false_alert(99, {"segments": [{"start_s": 0, "end_s": -1, "label": "positive"}]})


def test_summarize_reports_scenes_and_rates():
    rows = [{"scene": "a", "outcome": "TP", "duration_s": 1800, "false_alerts": 0, "alert_delay_s": 2.0},
            {"scene": "a", "outcome": "FP", "duration_s": 1800, "false_alerts": 2, "alert_delay_s": None},
            {"scene": "b", "outcome": "FN", "duration_s": 60, "false_alerts": 0, "alert_delay_s": None},
            {"scene": "b", "outcome": "-", "duration_s": 9999, "false_alerts": 0, "alert_delay_s": None}]
    t = batch_run.summarize(rows)
    assert (t["TP"], t["FP"], t["FN"], t["unlabeled"]) == (1, 1, 1, 1)
    assert t["precision"]["value"] == t["recall"]["value"] == 0.5
    assert t["false_alerts"]["count"] == 2 and t["false_alerts"]["hours"] == 1.017  # the unlabeled clip is left out
    groups = batch_run.by_scene(rows)
    assert batch_run.summarize(groups["a"])["recall"]["value"] == 1.0
    assert batch_run.summarize(groups["b"])["precision"]["n"] == 0
    assert "n=0" in batch_run.report_lines("b", batch_run.summarize(groups["b"]))[1]
