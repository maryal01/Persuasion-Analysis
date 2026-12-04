"""Stop a script early, with a message that says what to do, when it runs outside the project's environment.

The project needs Python 3.12+ (the pinned numpy does) and transformers 5 (requirements.txt). An older transformers fails later with
an error that does not name the cause: it cannot read the tokenizers saved with our models ("Tokenizer class
TokenizersBackend does not exist or is not currently imported"). This module reads the installed versions
without importing the packages, so it works even where importing them would fail.

Usage, at the top of a script, before importing torch, transformers or datasets:
    from common.environment import require_project_environment
    require_project_environment()
"""
import sys
from importlib.metadata import PackageNotFoundError, version

MIN_PYTHON = (3, 12)
MIN_TRANSFORMERS_MAJOR = 5


def require_project_environment() -> None:
    """Exit with instructions if this interpreter is older than 3.12 or lacks transformers 5."""
    problems = []
    min_python = ".".join(map(str, MIN_PYTHON))
    if sys.version_info < MIN_PYTHON:
        problems.append(f"Python {sys.version.split()[0]} is older than {min_python}")
    try:
        transformers_version = version("transformers")
        if int(transformers_version.split(".")[0]) < MIN_TRANSFORMERS_MAJOR:
            problems.append(f"transformers {transformers_version} is older than {MIN_TRANSFORMERS_MAJOR} "
                            "(requirements.txt pins the version the project used)")
    except PackageNotFoundError:
        problems.append("transformers is not installed")
    if problems:
        raise SystemExit(
            f"This Python ({sys.executable}) is not the project's environment: {'; '.join(problems)}.\n"
            "Activate the environment made by scripts/setup.sh (source .venv/bin/activate) and rerun, or make it\n"
            f"first with `bash scripts/setup.sh`, which uses uv or finds a Python {min_python}+ itself (or takes PYTHON=/path/to/python3.12).\n"
            f"Any Python {min_python}+ environment with `pip install -r requirements.txt` works too; see Setup in README.md.")
