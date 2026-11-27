"""Export prepared benchmark episodes in the native TacMind-0 JSONL format."""

from pathlib import Path

from policy.data import export_episode_jsonl


def export_jsonl(cfg, manifest):
    """Map Deformation images to the native model's historical marker slots."""
    from policy.tacmind0.representation import validate
    validate(manifest, cfg["prepared_root"])
    destination = Path(cfg["output_dir"]) / "tacmind0_data"
    tactile = (("marker_left", "deformation_left"), ("marker_right", "deformation_right"))
    return export_episode_jsonl(cfg["prepared_root"], destination, manifest["episodes"], tactile_images=tactile)
