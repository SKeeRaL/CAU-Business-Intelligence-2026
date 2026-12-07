"""Run the whole pipeline for one repository: collect, build, features, EDA, train and evaluate.

Usage:
    python -m src.run_pipeline --repo pydantic/pydantic
"""
import argparse

from src.collect import github_issues
from src.config import DEFAULT_REPO
from src.data import build_dataset
from src.eval import eda
from src.features import build_features
from src.models import train_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    repo = parser.parse_args().repo

    print("== 1. collect");          github_issues.collect(repo)
    print("== 2. build dataset");    build_dataset.build(repo)
    print("== 3. features");         build_features.build(repo)
    print("== 4. exploratory");      eda.run(repo)
    print("== 5. train + evaluate"); train_eval.run(repo)


if __name__ == "__main__":
    main()
