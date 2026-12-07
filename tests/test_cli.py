import json
import subprocess


def test_installed_demo_writes_measured_results_and_plot(tmp_path):
    run = subprocess.run(["anchor-audit", "--output", str(tmp_path)], check=True, capture_output=True, text=True)
    summary = json.loads(run.stdout)
    assert summary["validation"]["planar_reference_cases"] == 160
    assert summary["validation"]["max_planar_loss_discrepancy"] < 1e-11
    data = json.loads((tmp_path/"metrics.json").read_text())
    assert len(data["noisy_anchors"]["replicates"]) == 64
    assert data["partial_anchors"]["maximum_anchor_mse_over_rotations"] == 0
    assert data["noisy_anchors"]["paired_mc_standard_error"] > 0
    assert set(p.name for p in tmp_path.iterdir()) == {"metrics.json", "anchor_geometry.png"}
    assert (tmp_path/"anchor_geometry.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
