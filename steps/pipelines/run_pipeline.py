import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from steps.pipelines.training_pipeline import run_training_pipeline

if __name__ == "__main__":
    run_training_pipeline()
