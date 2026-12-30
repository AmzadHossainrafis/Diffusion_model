import os
from pathlib import Path


def find_project_root():
    """
    Locates the project root, i.e. the directory containing config/config.yaml and
    src/Diffusion. Checking for both avoids picking up another project's config.

    Uses the DIFFUSION_ROOT environment variable if set. Otherwise searches upwards
    from the current directory, then from this file (editable installs).
    """
    env_root = os.environ.get("DIFFUSION_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            has_config = (candidate / "config" / "config.yaml").is_file()
            if has_config and (candidate / "src" / "Diffusion").is_dir():
                return candidate

    raise FileNotFoundError(
        "Could not find the Diffusion project. Run from inside the project or set DIFFUSION_ROOT."
    )


PROJECT_ROOT = find_project_root()
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def resolve_path(path):
    """Resolves a path relative to the project root. Absolute paths are unchanged."""
    return str(PROJECT_ROOT / Path(path).expanduser())
