"""Regression test: the E6 report manifest must not re-assert the withdrawn
per-block generation-commit claim."""
import json
from pathlib import Path

from pim_predecoder.scripts.e6_report import GIT_COMMIT_NOTE

ROOT = Path(__file__).resolve().parents[1]


def test_note_matches_archived_manifests():
    for m in ("results/revision_n100k/e6_full/reproducibility_manifest.json",
              "results/revision_n100k/e6_final/matched/reproducibility_manifest.json"):
        note = json.loads((ROOT / m).read_text())["git_commit_note"]
        assert note == GIT_COMMIT_NOTE, m


def test_note_does_not_claim_per_block_commit():
    assert "data-generation commit of each block file" not in GIT_COMMIT_NOTE
    assert "not recoverable" in GIT_COMMIT_NOTE
