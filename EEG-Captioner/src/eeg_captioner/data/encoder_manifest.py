"""Build the one-window/25-label manifest used for EEG encoder training."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from eeg_captioner.io import read_jsonl, sha256, write_json


NUM_HEADS = 25
LABEL_COLUMNS = tuple(f"label_{head}" for head in range(NUM_HEADS))
VALID_LABEL_SQL = " OR ".join(f"{column} != -100" for column in LABEL_COLUMNS)


def _resolved_from_jsonl(jsonl_path: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = jsonl_path.parent / path
    return path.resolve()


def _same(existing, incoming, key: str, segment_id: str) -> None:
    if existing != incoming:
        raise ValueError(
            f"Inconsistent {key} for segment {segment_id}: "
            f"{existing!r} != {incoming!r}"
        )


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            yield line_number, value


def _create_tables(connection: sqlite3.Connection) -> None:
    label_sql = ", ".join(
        f"{column} INTEGER NOT NULL DEFAULT -100" for column in LABEL_COLUMNS
    )
    connection.execute(
        "CREATE TABLE segments ("
        "segment_id TEXT PRIMARY KEY, split TEXT NOT NULL, "
        "eeg_path_abs TEXT NOT NULL, summary_path_abs TEXT NOT NULL, "
        "trial_index INTEGER NOT NULL, start_sample INTEGER NOT NULL, "
        "raw_segment_id TEXT NOT NULL, source_path TEXT NOT NULL, "
        "seizure_label INTEGER NOT NULL, seizure_fraction REAL NOT NULL, "
        f"{label_sql}"
        ") WITHOUT ROWID"
    )
    connection.execute("CREATE INDEX segments_split ON segments(split)")


def _ingest_split(
    qa_path: Path,
    split: str,
    connection: sqlite3.Connection,
    questions: list[dict],
) -> tuple[Counter, dict[int, Counter]]:
    rejection_counts = Counter()
    class_counts: dict[int, Counter] = {
        head: Counter() for head in range(NUM_HEADS)
    }
    identity_columns = (
        "split",
        "eeg_path_abs",
        "summary_path_abs",
        "trial_index",
        "start_sample",
        "raw_segment_id",
        "source_path",
        "seizure_label",
        "seizure_fraction",
    )

    for line_number, qa in _iter_jsonl(qa_path):
        location = f"{qa_path}:{line_number}"
        required = (
            "segment_id",
            "eeg_path",
            "summary_path",
            "trial_index",
            "start_sample",
            "seizure_label",
            "seizure_fraction",
            "question_id",
            "question_type",
            "answer_index",
        )
        missing = [key for key in required if key not in qa]
        if missing:
            raise ValueError(f"Missing encoder fields {missing} at {location}")

        segment_id = str(qa["segment_id"])
        identity = {
            "split": split,
            "eeg_path_abs": str(
                _resolved_from_jsonl(qa_path, str(qa["eeg_path"]))
            ),
            "summary_path_abs": str(
                _resolved_from_jsonl(qa_path, str(qa["summary_path"]))
            ),
            "trial_index": int(qa["trial_index"]),
            "start_sample": int(qa["start_sample"]),
            "raw_segment_id": str(qa.get("raw_segment_id", "")),
            "source_path": str(qa.get("source_path", "")),
            "seizure_label": int(qa["seizure_label"]),
            "seizure_fraction": float(qa["seizure_fraction"]),
        }
        if identity["seizure_label"] not in (0, 1):
            raise ValueError(f"seizure_label must be binary at {location}")

        existing = connection.execute(
            "SELECT " + ", ".join(identity_columns) +
            " FROM segments WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()
        if existing is None:
            connection.execute(
                "INSERT INTO segments("
                "segment_id, " + ", ".join(identity_columns) +
                ") VALUES (" + ", ".join("?" for _ in range(10)) + ")",
                (segment_id, *(identity[key] for key in identity_columns)),
            )
        else:
            for key, value, old_value in zip(
                identity_columns,
                (identity[key] for key in identity_columns),
                existing,
            ):
                _same(old_value, value, key, segment_id)

        head = qa.get("head_index")
        if head is None:
            if qa.get("question_type") != "seizure_presence":
                raise ValueError(
                    f"Unexpected headless QA for segment {segment_id}: "
                    f"{qa.get('question_id')}"
                )
            continue
        head = int(head)
        if head < 0 or head >= NUM_HEADS:
            raise ValueError(f"Invalid head_index={head} for segment {segment_id}")
        question = questions[head]
        if str(qa["question_id"]) != str(question["id"]):
            raise ValueError(
                f"Question/head mismatch for segment {segment_id}: "
                f"head {head} expects {question['id']}, got {qa['question_id']}"
            )
        answer_index = int(qa["answer_index"])
        if answer_index < 0 or answer_index >= len(question["options"]):
            raise ValueError(
                f"Invalid answer_index={answer_index} for head={head}, "
                f"segment={segment_id}"
            )
        column = LABEL_COLUMNS[head]
        changed = connection.execute(
            f"UPDATE segments SET {column} = ? "
            f"WHERE segment_id = ? AND {column} = -100",
            (answer_index, segment_id),
        ).rowcount
        if changed != 1:
            raise ValueError(
                f"Duplicate encoder label for segment={segment_id}, head={head}"
            )
        class_counts[head][answer_index] += 1

    count = int(
        connection.execute(
            f"SELECT COUNT(*) FROM segments WHERE split = ? AND ({VALID_LABEL_SQL})",
            (split,),
        ).fetchone()[0]
    )
    if count == 0:
        raise ValueError(f"No encoder rows generated for split={split}")
    empty = int(
        connection.execute(
            f"SELECT COUNT(*) FROM segments WHERE split = ? AND NOT ({VALID_LABEL_SQL})",
            (split,),
        ).fetchone()[0]
    )
    if empty:
        rejection_counts["no_valid_property_label"] = empty
    return rejection_counts, class_counts


def build_encoder_manifest(
    train_qa: str | Path,
    val_qa: str | Path,
    test_qa: str | Path,
    output: str | Path,
    *,
    allow_incomplete_train_coverage: bool = False,
) -> dict:
    """Combine official TUSZ partitions into the encoder training manifest."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite encoder manifest: {output}")
    sources = {
        "train": Path(train_qa),
        "val": Path(val_qa),
        "test": Path(test_qa),
    }
    for split, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} rule-QA JSONL: {path}")

    questions_path = Path(__file__).with_name("questions_25.jsonl")
    questions = read_jsonl(questions_path)
    if len(questions) != NUM_HEADS:
        raise ValueError(f"Expected {NUM_HEADS} encoder questions")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    connection = None
    manifest_file = None
    try:
        db_handle = tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".sqlite",
            delete=False,
        )
        db_path = Path(db_handle.name)
        db_handle.close()
        temporary_paths.append(db_path)
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        _create_tables(connection)

        rejections = Counter()
        support: dict[str, dict[int, Counter]] = {}
        for split, qa_path in sources.items():
            split_rejections, class_counts = _ingest_split(
                qa_path.resolve(), split, connection, questions
            )
            rejections.update(
                {
                    f"{split}/{key}": value
                    for key, value in split_rejections.items()
                }
            )
            support[split] = class_counts
        connection.commit()

        patients_by_split: dict[str, set[str]] = {
            split: set() for split in sources
        }
        for split, eeg_path in connection.execute(
            f"SELECT DISTINCT split, eeg_path_abs FROM segments "
            f"WHERE {VALID_LABEL_SQL}"
        ):
            patients_by_split[str(split)].add(Path(eeg_path).stem)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = patients_by_split[left] & patients_by_split[right]
            if overlap:
                raise ValueError(
                    f"Subject/H5 leakage between {left} and {right}: "
                    f"{sorted(overlap)[:10]}"
                )

        missing_train_classes = []
        for head, question in enumerate(questions):
            for class_index, option in enumerate(question["options"]):
                if support["train"][head][class_index] == 0:
                    missing_train_classes.append(
                        {
                            "head_index": head,
                            "question_id": question["id"],
                            "class_index": class_index,
                            "option": option,
                        }
                    )
        if missing_train_classes and not allow_incomplete_train_coverage:
            raise ValueError(
                "Train split is missing classes required by the balanced sampler; "
                "inspect the metadata or use --allow-incomplete-train-coverage only "
                "for a smoke test"
            )

        manifest_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        )
        manifest_tmp = Path(manifest_file.name)
        temporary_paths.append(manifest_tmp)
        fixed_columns = (
            "segment_id",
            "eeg_path_abs",
            "summary_path_abs",
            "trial_index",
            "start_sample",
            "raw_segment_id",
            "source_path",
            "seizure_label",
            "seizure_fraction",
        )
        split_counts = Counter()
        with manifest_file:
            for split in sources:
                cursor = connection.execute(
                    "SELECT " + ", ".join(fixed_columns + LABEL_COLUMNS) +
                    f" FROM segments WHERE split = ? AND ({VALID_LABEL_SQL}) "
                    "ORDER BY segment_id",
                    (split,),
                )
                for values in cursor:
                    fixed = dict(zip(fixed_columns, values[: len(fixed_columns)]))
                    labels = [int(value) for value in values[len(fixed_columns):]]
                    record = {
                        "id": fixed["segment_id"],
                        "raw_segment_id": fixed["raw_segment_id"],
                        "source_path": fixed["source_path"],
                        "seizure_label": int(fixed["seizure_label"]),
                        "seizure_fraction": float(fixed["seizure_fraction"]),
                        "labels": labels,
                        "valid_label_count": sum(label != -100 for label in labels),
                        "split": split,
                        "eeg_path": os.path.relpath(
                            fixed["eeg_path_abs"], output.parent.resolve()
                        ),
                        "summary_path": os.path.relpath(
                            fixed["summary_path_abs"], output.parent.resolve()
                        ),
                        "trial_index": int(fixed["trial_index"]),
                        "start_sample": int(fixed["start_sample"]),
                    }
                    manifest_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    split_counts[split] += 1

        metadata = {
            "schema": 1,
            "task": "eeg_encoder_25_heads",
            "segments": int(sum(split_counts.values())),
            "splits": dict(split_counts),
            "split_policy": {
                "train": "TUSZ train",
                "val": "TUSZ dev",
                "test": "TUSZ eval",
            },
            "questions_sha256": sha256(questions_path),
            "source_qa": {
                split: {
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                }
                for split, path in sources.items()
            },
            "valid_labels": {
                split: int(
                    sum(sum(counter.values()) for counter in head_counts.values())
                )
                for split, head_counts in support.items()
            },
            "class_support": {
                split: {
                    questions[head]["id"]: {
                        str(class_index): int(counter[class_index])
                        for class_index in range(len(questions[head]["options"]))
                    }
                    for head, counter in head_counts.items()
                }
                for split, head_counts in support.items()
            },
            "missing_train_classes": missing_train_classes,
            "rejections": dict(rejections),
            "note": (
                "Seizure labels are retained as metadata only; encoder supervision "
                "remains the original fixed 25 signal-property heads."
            ),
        }
        manifest_tmp.replace(output)
        write_json(output.with_suffix(".metadata.json"), metadata)
        return metadata
    finally:
        if manifest_file is not None and not manifest_file.closed:
            manifest_file.close()
        if connection is not None:
            connection.close()
        for path in temporary_paths:
            if path.exists():
                path.unlink()
