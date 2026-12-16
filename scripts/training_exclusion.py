"""Build and check the training-only public 10k view for the fixed exclusion (DQ08)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RULE = "dq08-v2"
USER = 8902  # Public 10k partition, never a donor ID.
# The December 16 decision extends the original 500k exclusion only through the
# adjacent 1,856,738 reviews. Physical Parquet order, zero-based, half-open.
START, STOP = 478_000, 2_834_738
PARTITION = f"revlogs/user_id={USER}"
FILE = f"{PARTITION}/data.parquet"
EXPORTS = {
    # Dataset revision -> (repository, SHA-256 of the entire original partition).
    "75299740cff05894ef42d7ad990666691efdd2da": (
        "open-spaced-repetition/anki-revlogs-10k",
        "c8b2424e2b5c7820db7ee64de09232bb46cf271d5f51050762027868a4d67ae7"),
    "93a7e8242690022d75943f67943901f81c556b0e": (
        "open-spaced-repetition/anki-revlogs-10k-id",
        "34790cbe862f7788dd08a7b346b07b9b2573962c6610676efd14660228226246"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_partition(root, expected):
    folder = root / PARTITION
    if list(folder.iterdir()) != [root / FILE] or sha256(root / FILE) != expected:
        raise ValueError(f"{RULE}: changed or ambiguous partition. Verify the original interval before training.")


def retained(table):
    import pyarrow as pa
    if len(table) < STOP:
        raise ValueError(f"{RULE}: incomplete source history")
    return pa.concat_tables([table.slice(0, START), table.slice(STOP)])


def build_view(source, destination, manifest):
    """Only the filtered partition is rewritten. Treat every input and output as read-only."""
    import pyarrow.parquet as pq

    revision = manifest["revision"]
    repository, fingerprint = EXPORTS[revision]
    if manifest["repository"] != repository or FILE not in manifest["files"]:
        raise ValueError(f"{RULE}: unexpected source manifest")
    original = pq.ParquetFile(source / FILE).read(use_threads=False)
    if len(original) != STOP:
        raise ValueError(f"{RULE}: re-identify the interval in this export before training")
    expected = retained(original)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        view = Path(temp) / "dataset"
        (view / PARTITION).mkdir(parents=True)
        pq.write_table(expected, view / FILE)
        actual = pq.ParquetFile(view / FILE).read(use_threads=False)
        if not actual.equals(expected, check_metadata=True):
            raise ValueError(f"{RULE}: retained reviews differ after writing")
        # Never write through a link. Publish the whole view only after all partitions exist.
        for name in manifest["files"]:
            if name in (FILE, ".gitattributes", "README.md"):
                continue
            if name != "LICENSE" and not re.fullmatch(r"(cards|decks|revlogs)/user_id=[0-9]+/data\.parquet", name):
                raise ValueError(f"{RULE}: unexpected manifest entry {name!r}")
            path = view / name
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(source / name, path)
        receipt = {"rule": RULE, "source_revision": revision, "source_sha256": fingerprint,
                   "removed_range": [START, STOP], "retained": len(actual), "sha256": sha256(view / FILE)}
        (view / "training.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        view.rename(destination)


def verify_view(view, revision):
    """Reject stale, unfiltered or mixed partitions before workers or caches are opened."""
    import pyarrow.parquet as pq

    source_revision = revision.removesuffix(f"+{RULE}")
    if source_revision not in EXPORTS or revision != f"{source_revision}+{RULE}":
        raise ValueError(f"{RULE}: expected a filtered training revision")
    receipt = read_json(view / "training.json")
    if (receipt["rule"] != RULE or receipt["source_revision"] != source_revision
            or receipt["source_sha256"] != EXPORTS[source_revision][1]
            or receipt["removed_range"] != [START, STOP] or receipt["retained"] != START):
        raise ValueError(f"{RULE}: inconsistent training receipt")
    check_partition(view, receipt["sha256"])
    if pq.ParquetFile(view / FILE).metadata.num_rows != START:
        raise ValueError(f"{RULE}: stale training partition length")
    return receipt


def training_view(source, revision):
    source = Path(source).resolve()
    if revision not in EXPORTS:
        raise ValueError(f"{RULE}: unverified public export. Identify the original reviews first.")
    manifest = read_json(source / "download_manifest.json")
    if manifest["revision"] != revision or manifest["repository"] != EXPORTS[revision][0]:
        raise ValueError(f"{RULE}: dataset and run revisions disagree")
    check_partition(source, EXPORTS[revision][1])
    view = ROOT / "artifacts" / "training-data" / RULE / revision
    if not view.exists():
        build_view(source, view, manifest)
    filtered = f"{revision}+{RULE}"
    verify_view(view, filtered)
    return view, filtered


def public_export(path, revision):
    if revision in EXPORTS or str(revision).endswith(f"+{RULE}"):
        return True
    if str(revision).partition("+")[0] in EXPORTS:
        raise ValueError(f"{RULE}: stale training revision. Prepare fresh inputs from the pinned export.")
    manifest = path / "download_manifest.json"
    if (path / "training.json").exists() or path.name.startswith("anki-revlogs-10k") or (
            manifest.exists() and read_json(manifest).get("repository") in {v[0] for v in EXPORTS.values()}):
        raise ValueError(f"{RULE}: unverified public export")
    return False


def training_config(config, root=ROOT):
    """Return a new run config after the split is frozen. Keep evaluation-only users untouched."""
    if USER not in config["train_users"]:
        return config
    revision = config["dataset_revision"]
    source = root / config["dataset_path"]
    if not public_export(source, revision):
        return config
    if any(USER in config.get(k, []) for k in ("validation_users", "quick_validation_users", "final_test_users")):
        raise ValueError(f"{RULE}: training and evaluation must be disjoint")
    if revision.endswith(f"+{RULE}"):
        verify_view(source, revision)
        if config["review_counts"][str(USER)] != START:
            raise ValueError(f"{RULE}: stale review count")
        return config
    counts = dict(config["review_counts"])
    if counts[str(USER)] != STOP:
        raise ValueError(f"{RULE}: unexpected unfiltered review count")
    view, filtered = training_view(source, revision)
    counts[str(USER)] = START
    return dict(config, dataset_path=str(view), dataset_revision=filtered, review_counts=counts,
                training_reviews_per_epoch=sum(counts[str(u)] for u in config["train_users"]))


def exposure(rows):
    return sum(row["train_range"][1] - row["train_range"][0] for row in rows)


def prepare_two_pass(protocol, decay, root=ROOT):
    """Derive fresh Tiny pass-one inputs from a full, unresumed two-pass template."""
    full = protocol["full_run"]
    before = exposure(protocol["rows"])
    expected = {"total_reviews": 2 * before, "reviews_offset": 0, "segment": True}
    if (full.get("resumed") or full.get("lr_resume") != expected
            or decay["training_reviews_after_trims"] != before):
        raise ValueError(f"{RULE}: expected a fresh two-pass template")
    target = [r for r in protocol["rows"] if r["user_id"] == USER]
    if (len(target) != 1 or target[0]["available_reviews"] != STOP
            or target[0]["train_range"] != [0, STOP] or target[0]["validation_range"] != [0, STOP]):
        raise ValueError(f"{RULE}: expected exactly one original full history")
    path, revision = training_view(root / protocol["dataset_path"], protocol["dataset_revision"])
    updated = dict(target[0], available_reviews=START, train_range=[0, START], validation_range=[0, START])
    rows = [updated if r["user_id"] == USER else r for r in protocol["rows"]]
    after = exposure(rows)
    nominal = sum(row["available_reviews"] for row in rows)
    if nominal != decay["training_reviews"] - (STOP - START):
        raise ValueError(f"{RULE}: inconsistent template review budget")
    full = dict(full, lr_resume=dict(full["lr_resume"], total_reviews=2 * after))
    prepared = dict(protocol, dataset_path=str(path), dataset_revision=revision, rows=rows, full_run=full)
    check_protocol(prepared)
    details = dict(decay["sm130"], reviews_per_pass=after, schedule_total_reviews=2 * after)
    return prepared, dict(decay, training_reviews=nominal, training_reviews_after_trims=after, sm130=details,
                          lr=f"Two passes of {after:,} reviews, {2 * after:,} total", dataset_revision=revision)


def check_protocol(protocol, root=ROOT, *, require_public=False):
    """Also callable on frozen protocols prepared by a separate factory worktree."""
    rows = [row for row in protocol["rows"] if row["user_id"] == USER]
    if not rows:
        return False
    revision = protocol["dataset_revision"]
    view = (root / protocol["dataset_path"]).resolve()
    if not public_export(view, revision):
        if require_public:
            raise ValueError(f"{RULE}: cannot verify this training source")
        return False
    if any(row["user_id"] == USER for row in protocol.get("evaluation_rows", [])):
        raise ValueError(f"{RULE}: training and evaluation must be disjoint")
    verify_view(view, revision)
    override = os.environ.get("GPU_R01_SHARED_DATA_PATH")
    if override and (root / override).resolve() != view:
        raise ValueError(f"{RULE}: shared dataset override bypasses training inputs")
    for row in rows:
        begin, end = row["train_range"]
        if row["available_reviews"] != START or not 0 <= begin <= end <= START:
            raise ValueError(f"{RULE}: stale training range")
    full = protocol.get("full_run", {})
    schedule = full.get("lr_resume")
    if schedule:
        remaining = exposure(protocol["rows"])
        offset, total = schedule["reviews_offset"], schedule["total_reviews"]
        if schedule.get("segment"):
            if offset < 0 or offset + remaining > total:
                raise ValueError(f"{RULE}: segment exceeds the review budget")
            if not offset and not full.get("resumed") and total != 2 * remaining:
                raise ValueError(f"{RULE}: stale first-pass schedule")
        elif offset + remaining != total:
            raise ValueError(f"{RULE}: stale remaining review budget")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Build or verify the view of a pinned public export")
    mode.add_argument("--protocol", type=Path, help="Check a prepared training protocol before launch")
    args = parser.parse_args()
    if args.source:
        revision = read_json(args.source / "download_manifest.json")["revision"]
        path, revision = training_view(args.source, revision)
        print(json.dumps({"dataset_path": str(path), "dataset_revision": revision, "removed": STOP - START}))
    else:
        checked = check_protocol(read_json(args.protocol), require_public=True)
        print(f"{RULE}: filtered partition verified" if checked else f"{RULE}: affected user absent from training rows")
