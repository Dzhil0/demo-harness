"""Filesystem and test tools used by Brain, Builder and Tester."""

import os
import pathlib
import subprocess

from pathlib import Path
from datetime import datetime
from fnmatch import fnmatch

from langchain_core.tools import tool

from config import settings
from langgraph.checkpoint.postgres import PostgresSaver

PROJECT_ROOT = settings.project_root.expanduser().resolve()
IGNORED_DIRECTORIES = {
    ".git",
    ".vs",
    "bin",
    "obj",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
}
IGNORED_FILES = {".env", ".env.local", ".env.development", ".env.production"}
IGNORED_FILE_PATTERNS = (
    "appsettings*.json",
    "*.config",
    "launchSettings.json",
    "*.user",
)
SAFE_ENV = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SystemRoot",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "DOTNET_ROOT",
    "DOTNET_CLI_HOME",
    "DOTNET_CLI_TELEMETRY_OPTOUT",
    "DOTNET_NOLOGO",
    "DOTNET_SKIP_FIRST_TIME_EXPERIENCE",
    "NUGET_PACKAGES",
)

def safe_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in SAFE_ENV}
    env.update({k: v for k, v in os.environ.items() if k.startswith("DOTNET_")})
    env.setdefault("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
    env.setdefault("DOTNET_NOLOGO", "1")
    return env


def safe_path_for_project(path: str) -> pathlib.Path:
    """Resolve a relative project path and reject traversal outside the root."""
    candidate = (PROJECT_ROOT / path).resolve()
    try:
        candidate.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Path is outside the configured project root") from exc
    return candidate


def is_test_path(path: pathlib.Path) -> bool:
    """Recognize common .NET and Python test folders and file names."""
    relative_parts = path.relative_to(PROJECT_ROOT).parts
    lowered_parts = [part.lower() for part in relative_parts]
    filename = path.name.lower()

    if any(
        part in {"test", "tests"} or part.endswith(".tests")
        for part in lowered_parts[:-1]
    ):
        return True

    if filename.endswith((".tests.csproj", ".test.csproj", "_test.py")):
        return True
    if filename.startswith("test_") and filename.endswith(".py"):
        return True
    if filename.endswith(("test.cs", "tests.cs")):
        return True
    return False

def _is_sensitive_or_ignored(path: pathlib.Path) -> bool:
    relative = path.relative_to(PROJECT_ROOT)
    if any(part.lower() in IGNORED_DIRECTORIES for part in relative.parts[:-1]):
        return True

    name = path.name.lower()
    if name in IGNORED_FILES:
        return True
    if name.startswith(".env."):
        return True
    if any(fnmatch(name, pat) for pat in IGNORED_FILE_PATTERNS):
        return True
    if path.suffix.lower() in {".pem", ".pfx", ".key"}:
        return True
    return False


def list_project_files(directory: str = ".") -> list[str]:
    """Return project-relative file paths without secrets or build artifacts."""
    root = safe_path_for_project(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a project directory: {directory}")

    result: list[str] = []
    for path in root.rglob("*"):
        if path.is_file() and not _is_sensitive_or_ignored(path):
            result.append(path.relative_to(PROJECT_ROOT).as_posix())
    return sorted(result)


def read_project_file(path: str) -> str:
    """Read a text file from the project, refusing secret and binary files."""
    target = safe_path_for_project(path)
    if _is_sensitive_or_ignored(target):
        raise PermissionError("Reading secret or ignored files is not allowed")
    if not target.exists():
        raise FileNotFoundError(path)
    if not target.is_file():
        raise IsADirectoryError(path)
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not UTF-8 text: {path}") from exc

def save_session_log(session_id, graph, config):
    snapshot = graph.get_state(config)
    ledger = snapshot.values.get("context_ledger", [])
    sessions_dir = Path("sessions")
    sessions_dir.mkdir(exist_ok=True)
    date = datetime.now().strftime("%Y-%m-%d")
    file_path = sessions_dir / f"{session_id}_{date}.txt"
    with file_path.open("w", encoding="utf-8") as file:
        file.write(f"session_id: {session_id}\n")
        for index, entry in enumerate(ledger, start=1):
            file.write(f"\nentry_{index}:\n")
            if isinstance(entry, dict):
                for key, value in entry.items():
                    file.write(f" {key}: {value}\n")
            else: file.write(f" value: {entry}\n")
    return file_path

@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file inside the project. Secret files are blocked."""
    return read_project_file(path)


@tool
def list_files(directory: str = ".") -> list[str]:
    """List project-relative files in a directory, excluding secrets and build output."""
    return list_project_files(directory)


@tool
def write_file(path: str, content: str) -> dict[str, str]:
    """Write a UTF-8 text file inside the project; test files cannot be changed."""
    target = safe_path_for_project(path)
    if _is_sensitive_or_ignored(target):
            raise PermissionError("Writing secret or ignored files is not allowed")
    if is_test_path(target):
            raise PermissionError(f"Builder is not allowed to modify test files: {path}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"status": "written", "path": target.relative_to(PROJECT_ROOT).as_posix()}


def run_tests() -> dict[str, int | str | None]:
    """Run the project's .NET tests; this is called by Tester, never by Builder."""
    if not PROJECT_ROOT.exists():
        return {"exit_code": None, "output": "Project root does not exist."}

    try:
        result = subprocess.run(
            ["dotnet", "test", "--nologo"],
            cwd=PROJECT_ROOT,
            env=safe_env(),
            capture_output=True,
            text=True,
            timeout=settings.test_timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return {"exit_code": None, "output": "The dotnet CLI was not found."}
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return {
            "exit_code": None,
            "output": (output + "\nTest run timed out.")[-settings.test_output_limit :],
        }

    output = result.stdout + result.stderr
    return {
        "exit_code": result.returncode,
        "output": output[-settings.test_output_limit :],
    }
