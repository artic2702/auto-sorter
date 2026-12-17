# Contributing to Auto-Sorter

Thank you for your interest in contributing to Auto-Sorter!

## Prerequisites

- Windows 10 or 11 (x64)
- Python 3.12 (`>=3.12,<3.13`)

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

## Running Tests & Linting

```powershell
ruff check autosorter tests tools packaging
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

## Project Guidelines

- **100% Offline & Privacy-First:** Never introduce telemetry, analytics, update checks, or outbound network calls in application code or packaging scripts.
- **No Personal Data:** Never commit personal photos, `.autosorter/` folders, `library.db` files, personal Windows paths, or personal names in code, tests, or documentation. Tests must run against isolated temporary data (`tmp_path`).
- **Focused Changes:** Keep pull requests small and single-purpose, and add regression tests for bug fixes or lifecycle changes.
- **Licensing Note:** Project licensing is currently under review by the maintainer.
