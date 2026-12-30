from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path

import pytest
from test_worker_adapters import _cli, _fake

from legion.cli.main import main
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_OK, InvalidInputError

pytest_plugins = ("test_worker_adapters",)

SCREEN = "--attach-screenshot"
GATE = "--attach-gate-json"


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


PNG = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\0\0"))
    + _png_chunk(b"IEND", b"")
)


@pytest.fixture
def review(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(repo.parent)
    (repo / "ui").mkdir()
    for index in range(5):
        (repo / f"ui/{index}.png").write_bytes(PNG)
    (repo / "gate.json").write_text('{"marker":"INLINE_SENTINEL"}')
    for provider in ("agy", "codex"):
        _fake(
            repo,
            provider,
            """import json
args = sys.argv[1:]
capture = Path.cwd().parent / "spawned"
capture.touch()
if "-o" in args:
    Path(args[args.index("-o") + 1]).write_text("findings")
    prompt = sys.stdin.read()
else:
    prompt = next(arg.removeprefix("--print=") for arg in args if arg.startswith("--print="))
capture.write_text(json.dumps([args, prompt]))
print("findings")
""",
        )
    return repo


@pytest.mark.parametrize(("provider", "count"), [("agy", 0), ("agy", 4), ("codex", 2), ("codex", 1)])
def test_review_attachments(review: Path, provider: str, count: int) -> None:
    args = _cli(review, provider, "review")
    images = [f"ui/{index}.png" for index in range(count)]
    for image in images:
        args.extend([SCREEN, image])
    if count > 1:
        args.extend([GATE, "gate.json"])
    assert main(args) == EXIT_OK
    argv, prompt = json.loads((review.parent / "spawned").read_text())
    assert "Update value" in prompt
    assert "INLINE_SENTINEL" not in prompt
    if count > 1:
        assert "gate.json" in prompt
    if provider == "agy":
        assert all(image in prompt for image in images)
        assert re.search(
            r"\b(?:no|never|avoid|without|do not|must not|don't|forbid\w*)\b[^.\n]*\bBash\b",
            prompt,
            re.IGNORECASE,
        )
    else:
        assert argv[-2:] == ["--", "-"]
        assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--image"] == images
    assert str(review) not in prompt


@pytest.mark.parametrize(
    ("flag", "path"),
    [
        (SCREEN, "absolute"),
        (SCREEN, "ui/../ui/0.png"),
        (SCREEN, ".hidden/0.png"),
        (SCREEN, "ui/.hidden.png"),
        (SCREEN, "ui/tab\t.png"),
        (SCREEN, "link/0.png"),
        (SCREEN, "alias.png"),
        (SCREEN, "missing.png"),
        (SCREEN, "dir.png"),
        (SCREEN, "bad.png"),
        (SCREEN, "large.png"),
        (SCREEN, "ui/4.png"),
        (GATE, "alias.json"),
        (GATE, "bad.json"),
        (GATE, "large.json"),
        (GATE, "gate.json"),
    ],
)
def test_invalid_before_spawn(review: Path, capsys: pytest.CaptureFixture[str], flag: str, path: str) -> None:
    args = [*_cli(review, "agy", "review"), SCREEN, "ui/0.png"]
    if path == "absolute":
        path = str(review / "ui/0.png")
    elif path.startswith("alias"):
        (review / path).symlink_to("gate.json" if flag == GATE else "ui/0.png")
    elif path.startswith("link/"):
        (review / "link").symlink_to("ui", target_is_directory=True)
    elif path.startswith("dir"):
        (review / path).mkdir()
    elif path.startswith("bad"):
        (review / path).write_bytes(b"{" if flag == GATE else b"not a PNG")
    elif path.startswith("large"):
        limit = (1 if flag == GATE else 10) * 1024**2
        (review / path).write_bytes(
            b"{}" + b" " * (limit - 1) if flag == GATE else PNG.ljust(limit + 1, b"\0")
        )
    elif path == "ui/4.png":
        for index in range(1, 4):
            args.extend([SCREEN, f"ui/{index}.png"])
    elif path == "gate.json":
        args.extend([GATE, "gate.json"])
    elif path != "missing.png" and ".." not in path:
        (review / path).parent.mkdir(exist_ok=True)
        (review / path).write_bytes(PNG)
    assert main([*args, flag, path]) == EXIT_INVALID_INPUT
    assert not (review.parent / "spawned").exists()
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == InvalidInputError.error_code
    assert "unrecognized arguments" not in error["message"]


def test_only_reviews_can_attach(review: Path) -> None:
    assert main([*_cli(review, "codex"), GATE, "gate.json"]) == EXIT_INVALID_INPUT
    assert not (review.parent / "spawned").exists()


def test_gate_only(review: Path) -> None:
    assert main([*_cli(review, "agy", "review"), GATE, "gate.json"]) == EXIT_OK
    _, prompt = json.loads((review.parent / "spawned").read_text())
    assert "gate.json" in prompt
    assert ".git/" in prompt
    assert "INLINE_SENTINEL" not in prompt


@pytest.mark.parametrize("data", [b'{"v":NaN}', b"[]\xff", b"[" * 100_000 + b"]" * 100_000, b"true"])
def test_invalid_report(review: Path, data: bytes) -> None:
    (review / "gate.json").write_bytes(data)
    assert main([*_cli(review, "agy", "review"), GATE, "gate.json"]) == EXIT_INVALID_INPUT
    assert not (review.parent / "spawned").exists()


def test_direct_review_evidence(review: Path) -> None:
    from legion.worker import run_worker
    from legion.worker.evidence import ReviewEvidence

    with pytest.raises(InvalidInputError):
        ReviewEvidence(("../x\nINJECT",))
    with pytest.raises(InvalidInputError):
        run_worker(
            review,
            review.parent / "state",
            "agy",
            "review",
            "task",
            evidence=ReviewEvidence(("missing.png",)),
        )
    assert not (review.parent / "spawned").exists()
