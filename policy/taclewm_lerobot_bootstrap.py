"""Launch the native Tac-LeWM trainer with a LeRobot dataset adapter."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = ROOT / "policy/TacMind-0"
SOURCE = MODEL_SOURCE / "tacmind0/tactile/lewm/pretraining/upstream"
VENDOR = SOURCE / "third_party/le-wm"
sys.path[:0] = [str(ROOT), str(MODEL_SOURCE), str(SOURCE), str(VENDOR), str(VENDOR / "stable-worldmodel")]


def main():
    from tacbenchhub.models.lewm.visuo_jepa_train import run

    run()


if __name__ == "__main__":
    main()
