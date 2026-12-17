from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
setup(
    name="telco-churn",
    version="0.2.0",
    description="Customer churn analysis and prediction",
    packages=find_packages(),
    python_requires=">=3.12",
    install_requires=(root / "requirements.txt").read_text(encoding="utf-8").splitlines(),
)
