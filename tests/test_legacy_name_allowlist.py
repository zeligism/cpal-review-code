from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "tests", "scripts")
SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".sh"}

def test_legacy_adapter_name_references_are_absent() -> None:
    violations: list[str] = []
    legacy_token = "op" + "lora"
    legacy_title = "OP" + "LoRA"

    for scan_dir in SCAN_DIRS:
        for path in (REPO_ROOT / scan_dir).rglob("*"):
            if not path.is_file() or path.suffix not in SCAN_EXTENSIONS:
                continue

            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "tests/test_legacy_name_allowlist.py":
                continue
            if "/_stashed/" in rel or rel.startswith("src/_stashed/"):
                continue

            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if legacy_token not in line and legacy_title not in line:
                    continue
                violations.append(f"{rel}:{lineno}: {line.strip()}")

    assert not violations, (
        "Unexpected legacy adapter names found:\n"
        + "\n".join(violations)
    )


def test_legacy_prox_alias_references_are_absent() -> None:
    violations: list[str] = []
    legacy_token = "lm" + "bd"

    for scan_dir in SCAN_DIRS:
        for path in (REPO_ROOT / scan_dir).rglob("*"):
            if not path.is_file() or path.suffix not in SCAN_EXTENSIONS:
                continue

            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "tests/test_legacy_name_allowlist.py":
                continue
            if "/_stashed/" in rel or rel.startswith("src/_stashed/"):
                continue

            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if legacy_token not in line:
                    continue
                violations.append(f"{rel}:{lineno}: {line.strip()}")

    assert not violations, (
        "Unexpected legacy prox alias names found:\n"
        + "\n".join(violations)
    )
