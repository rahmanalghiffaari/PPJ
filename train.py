"""Entrypoint script to train the leak-free Heart Disease Prediction model and export artifacts."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.training import train_and_evaluate


def main() -> None:
    train_and_evaluate(
        data_path=ROOT_DIR / "kagglecolab" / "heart.csv",
        model_output_path=ROOT_DIR / "model.pkl",
        artifacts_dir=ROOT_DIR / "artifacts",
    )


if __name__ == "__main__":
    main()
