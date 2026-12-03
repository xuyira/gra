from pathlib import Path
import json
import numpy as np
import h5py
import pytest
import torch
import yaml
from eeg_captioner.channels import STANDARD_19_CHANNELS
from eeg_captioner.data.rules import MODEL_CHANNELS
from eeg_captioner.io import write_jsonl, read_jsonl


def make_h5(path, trials=1, sample_rate=200, seizure_intervals=None):
    rng = np.random.default_rng(72)
    signal = rng.normal(0, 5, (trials, 19, 2000)).astype(np.float32)
    signal += 12 * np.sin(2 * np.pi * 10 * np.arange(2000) / 200)[None, None, :]
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate"] = sample_rate
        f.attrs["presegmented_10s"] = True
        f.attrs["segment_duration_sec"] = 10.0
        f.attrs["reference_scheme"] = "average"
        f.attrs["preprocess_log"] = json.dumps({
            "bandpass_hz": [1.6, 70.0],
            "notch_hz": [60.0],
            "resample_to_hz": 200.0,
        })
        f["data"] = signal
        f["channels"] = np.asarray(STANDARD_19_CHANNELS, dtype="S")
        segment_ids = [f"trial{i}__seg0000" for i in range(trials)]
        f["trial_ids"] = np.asarray(segment_ids, dtype="S")
        f["segment_ids"] = np.asarray(segment_ids, dtype="S")
        f["source_paths"] = np.asarray(["synthetic.edf"] * trials, dtype="S")
        f["trial_lengths_in_samples"] = [2000] * trials
        if seizure_intervals is not None:
            counts = np.asarray([len(row) for row in seizure_intervals], dtype=np.int32)
            padded = np.full((trials, int(counts.max(initial=0)), 2), np.nan, dtype=np.float32)
            for trial_index, intervals in enumerate(seizure_intervals):
                if intervals:
                    padded[trial_index, :len(intervals)] = intervals
            f["seizure_interval_count"] = counts
            f["seizure_intervals_sec"] = padded
            fractions = np.asarray(
                [
                    min(
                        sum(
                            max(0.0, min(10.0, stop) - max(0.0, start))
                            for start, stop in intervals
                        ),
                        10.0,
                    )
                    / 10.0
                    for intervals in seizure_intervals
                ],
                dtype=np.float32,
            )
            f["seizure_fraction"] = fractions
            f["seizure_label"] = (fractions >= 0.15).astype(np.int8)


def test_preprocess_filters_units_and_h5(tmp_path, monkeypatch):
    mne = pytest.importorskip("mne")
    from eeg_captioner.preprocessing import tueg
    names = ["EEG " + n + "-REF" for n in MODEL_CHANNELS]
    rng = np.random.default_rng(3)
    data = rng.normal(0, 5e-6, (20, 4000))
    raw = mne.io.RawArray(data, mne.create_info(names, 250, "eeg"), verbose=False)
    monkeypatch.setattr(tueg.mne.io, "read_raw_edf", lambda *a, **kw: raw.copy())
    edf_path = tmp_path / "synthetic.edf"
    edf_path.touch()
    edf_path.with_suffix(".csv_bi").write_text(
        "# duration = 16.0 secs\n"
        "channel,start_time,stop_time,label,confidence\n"
        "TERM,0.0,2.0,bckg,1.0\n"
        "TERM,3.0,7.0,seiz,1.0\n"
        "TERM,6.0,12.0,seiz,1.0\n"
    )
    result = tueg.process_group(
        [str(edf_path)],
        str(tmp_path / "test.h5"),
        "s",
        list(STANDARD_19_CHANNELS),
    )
    assert result["status"] == "ok" and not result["errors"]
    with h5py.File(tmp_path / "test.h5", "r") as f:
        assert f.attrs["sample_rate"] == 200
        assert f["data"].shape == (1, 19, 2000)
        assert [v.decode() for v in f["channels"][:]] == list(STANDARD_19_CHANNELS)
        assert [v.decode() for v in f["segment_ids"][:]] == ["synthetic__seg0000"]
        assert f["segment_start_samples"][:].tolist() == [0]
        assert int(f.attrs["dropped_tail_samples_total"]) == 1200
        assert bool(f.attrs["presegmented_10s"])
        assert f.attrs["reference_scheme"] == "average"
        assert int(f.attrs["reference_channel_count"]) == 19
        np.testing.assert_allclose(
            f["data"][0].mean(axis=0), 0.0, atol=1e-5
        )
        assert 0.1 < float(f["data"][:].std()) < 10
        assert bool(f.attrs["has_labels"])
        assert f["seizure_interval_count"][:].tolist() == [1]
        np.testing.assert_allclose(f["seizure_intervals_sec"][0, 0], [3.0, 10.0])
        np.testing.assert_allclose(f["seizure_overlap_sec"][:], [7.0])
        np.testing.assert_allclose(f["seizure_fraction"][:], [0.7])
        assert f["seizure_label"][:].tolist() == [1]

    from eeg_captioner.data.dataset import load_eeg
    from eeg_captioner.data.segment_store import load_shared_segment

    shared = load_shared_segment(tmp_path / "test.h5", segment_id="synthetic__seg0000")
    assert shared.signal_uv.shape == (19, 2000)
    assert shared.parent_trial_id == "synthetic"
    assert shared.seizure_label == 1
    model_input = load_eeg(
        {"eeg_path": str(tmp_path / "test.h5"), "trial_index": 0, "start_sample": 0}
    )
    assert tuple(model_input.shape) == (20, 10, 200)
    np.testing.assert_allclose(
        model_input[:10].numpy().reshape(10, 2000), shared.signal_uv[:10] / 100.0
    )
    assert model_input[10].eq(0).all()
    np.testing.assert_allclose(
        model_input[11:].numpy().reshape(9, 2000), shared.signal_uv[10:] / 100.0
    )


def test_preprocess_excludes_short_recording_but_keeps_valid_window(
    tmp_path, monkeypatch
):
    from eeg_captioner.preprocessing import tueg

    short = tmp_path / "short.edf"
    valid = tmp_path / "valid.edf"
    short.touch()
    valid.touch()

    def fake_annotation(path):
        return {
            "intervals_sec": np.empty((0, 2), dtype=np.float32),
            "annotation_path": str(path) + ".csv_bi",
        }

    def fake_process(path, channel_order):
        n_samples = 1000 if Path(path).name == "short.edf" else 2000
        return {
            "error": None,
            "data": np.zeros((19, n_samples), dtype=np.float32),
            "n_samples": n_samples,
            "original_sfreq": 200.0,
            "source_path": str(path),
            "trial_id": Path(path).stem,
        }

    monkeypatch.setattr(tueg, "read_tusz_seizure_annotation", fake_annotation)
    monkeypatch.setattr(tueg, "process_single_edf", fake_process)
    output = tmp_path / "mixed.h5"
    result = tueg.process_group(
        [str(short), str(valid)],
        str(output),
        "subject",
        list(STANDARD_19_CHANNELS),
    )
    assert result["status"] == "ok"
    assert result["errors"] == []
    assert len(result["exclusions"]) == 1
    assert "at least 2000" in result["exclusions"][0]["reason"]
    with h5py.File(output, "r") as handle:
        assert handle["data"].shape == (1, 19, 2000)
        assert handle["segment_ids"][:].tolist() == [b"valid__seg0000"]


def test_missing_tusz_annotation_is_an_error(tmp_path):
    from eeg_captioner.preprocessing.tueg import read_tusz_seizure_annotation

    with pytest.raises(FileNotFoundError, match="Missing required TUSZ annotation"):
        read_tusz_seizure_annotation(str(tmp_path / "recording.edf"))


def test_zero_duration_tusz_seizure_row_is_ignored(tmp_path):
    from eeg_captioner.preprocessing.tueg import read_tusz_seizure_annotation

    edf_path = tmp_path / "recording.edf"
    edf_path.touch()
    edf_path.with_suffix(".csv_bi").write_text(
        "channel,start_time,stop_time,label,confidence\n"
        "TERM,0.0,0.0,seiz,1.0\n"
        "TERM,16.0,20.0,seiz,1.0\n",
        encoding="utf-8",
    )
    annotation = read_tusz_seizure_annotation(str(edf_path))
    np.testing.assert_allclose(annotation["intervals_sec"], [[16.0, 20.0]])

    edf_path.with_suffix(".csv_bi").write_text(
        "channel,start_time,stop_time,label,confidence\n"
        "TERM,-1.0,-1.0,seiz,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid seizure interval"):
        read_tusz_seizure_annotation(str(edf_path))


def test_feature_input_without_tusz_annotation_is_an_error(tmp_path):
    from eeg_captioner.features.io_tueg_h5 import read_input_meta

    path = tmp_path / "missing_annotation.h5"
    make_h5(path)
    with pytest.raises(ValueError, match="Missing required TUSZ annotation metadata"):
        read_input_meta(str(path))


@pytest.mark.parametrize(
    ("intervals", "start", "duration", "expected"),
    [
        ([[5.0, 15.0]], 0.0, 10.0, (5.0, 0.5, 1)),
        ([[0.0, 1.5]], 0.0, 10.0, (1.5, 0.15, 1)),
        ([[0.0, 1.49]], 0.0, 10.0, (1.49, 0.149, 0)),
        ([[5.0, 15.0]], 15.0, 10.0, (0.0, 0.0, 0)),
    ],
)
def test_seizure_segment_metadata_boundaries(intervals, start, duration, expected):
    from eeg_captioner.features.io_tueg_h5 import seizure_segment_metadata

    actual = seizure_segment_metadata(
        np.asarray(intervals, dtype=np.float32), start, duration
    )
    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == pytest.approx(expected[1])
    assert actual[2] == expected[2]


@pytest.mark.parametrize("archived", [False, True])
def test_features_summary_manifest(tmp_path, archived):
    from eeg_captioner.features.pipeline_runner import run_pipeline
    from eeg_captioner.cli import main
    from eeg_captioner.data.prepare import prepare
    from eeg_captioner.data.dataset import load_manifest, load_eeg
    raw = tmp_path / "processed"; raw.mkdir()
    for i in range(3):
        intervals = [[(2.0, 7.0)]] if i == 0 else [[]]
        make_h5(raw / f"s{i}.h5", seizure_intervals=intervals)
    config = yaml.safe_load((Path(__file__).parents[1] / "configs/features.yaml").read_text())
    config["input_root"] = str(raw); config["output_root"] = str(tmp_path / "features")
    config["features"]["source_network"]["enabled"] = False
    run_pipeline(config)
    from eeg_captioner.data.fit_calibration import fit_rule_calibration
    calibration_path = tmp_path / "qa_calibration.fitted.json"
    calibration_result = fit_rule_calibration(
        tmp_path / "features", raw, calibration_path
    )
    assert calibration_result["fit"]["status"] == "fitted"
    assert calibration_result["fit"]["patients"] == 3
    assert set(calibration_result["rules"]["temporal_pattern"]) == {"alpha", "gamma"}
    assert set(calibration_result["rules"]["lateral_dominance"]) == {"delta", "gamma"}
    with h5py.File(tmp_path / "features/s0.h5", "r") as f:
        assert f["meta/seizure_label"][:].tolist() == [[1]]
        np.testing.assert_allclose(f["meta/seizure_overlap_sec"][:], [[5.0]])
        np.testing.assert_allclose(f["meta/seizure_fraction"][:], [[0.5]])
    with h5py.File(tmp_path / "features/s1.h5", "r") as f:
        assert f["meta/seizure_label"][:].tolist() == [[0]]
    with h5py.File(tmp_path / "features/s2.h5", "r") as f:
        assert f["meta/seizure_label"][:].tolist() == [[0]]
        np.testing.assert_allclose(f["meta/seizure_fraction"][:], [[0.0]])
    main(["summaries", "--input-glob", str(tmp_path / "features/*.h5"), "--output-dir", str(tmp_path / "summaries")])
    from eeg_captioner.data.summaries import segment_summaries
    summaries = list(segment_summaries(tmp_path / "summaries"))
    assert len(summaries) == 3
    from eeg_captioner.data.rule_qa import export_rule_qa
    qa_path = tmp_path / "rule_qa.jsonl"
    qa_metadata = export_rule_qa(
        raw,
        tmp_path / "summaries",
        qa_path,
        calibration_path=calibration_path,
    )
    qa_rows = read_jsonl(qa_path)
    assert qa_metadata["segments_seen"] == 3
    assert qa_metadata["questions_per_segment"] == 26
    assert qa_metadata["calibration_id"]
    assert len(qa_metadata["calibration_sha256"]) == 64
    assert qa_metadata["qa_examples"] == len(qa_rows) > 0
    seizure_rows = [row for row in qa_rows if row["question_type"] == "seizure_presence"]
    assert len(seizure_rows) == 3
    assert {row["answer_label"] for row in seizure_rows} == {
        "Yes", "No"
    }
    assert all(row["head_index"] is None for row in seizure_rows)
    assert all(
        row["annotation_source"] in {"eeg_captioner_rule", "tusz_seizure_annotation"}
        for row in qa_rows
    )
    assert all("bin_consistent" not in row for row in qa_rows)
    assert all(row["answer_label"] in row["options"] for row in qa_rows)
    assert all(row["answer_index"] == row["options"].index(row["answer_label"]) for row in qa_rows)
    captions = tmp_path / "captions"; captions.mkdir()
    batch = captions / "batch"; batch.mkdir()
    for p in summaries:
        (batch / (p.stem + ".txt")).write_text("Synthetic EEG caption for pipeline testing.")
    if archived:
        import runpy
        package = runpy.run_path(str(Path(__file__).parents[1] / "scripts/package_captions.py"))["package"]
        package(captions, tmp_path / "archive", workers=1)
        captions = tmp_path / "archive"
    manifest = tmp_path / "manifest.jsonl"
    assert prepare(raw, tmp_path / "summaries", captions, manifest) == 3
    rows = load_manifest(manifest)
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    assert load_eeg(rows[0]).shape == (20, 10, 200)


def test_encoder_training_checkpoint_and_resume(tmp_path):
    from eeg_captioner.training.engine import train
    from eeg_captioner.models.checkpoint import export_encoder, load_encoder
    import eeg_captioner
    questions = read_jsonl(Path(eeg_captioner.__file__).parent / "data/questions_25.jsonl")
    rows = []
    for split in ("train", "val", "test"):
        make_h5(tmp_path / (split + ".h5"), trials=5)
        for i in range(5):
            rows.append({"id": f"{split}{i}", "eeg_path": split + ".h5", "summary_path": "unused.md",
                         "trial_index": i, "start_sample": 0, "split": split, "caption": "Synthetic test caption.",
                         "labels": [i % len(q["options"]) for q in questions]})
    manifest = tmp_path / "manifest.jsonl"; write_jsonl(manifest, rows)
    config = {"stage": "encoder", "manifest": str(manifest), "output_dir": str(tmp_path / "run"),
              "seed": 42, "device": "cpu", "d_model": 16, "spatial_layers": 1, "encoder_layers": 1,
              "decoder_layers": 1, "dropout": 0, "batch_size": 2, "gradient_accumulation_steps": 1,
              "max_steps": 2, "learning_rate": 0.001, "warmup_steps": 0, "eval_steps": 1,
              "eval_per_class": 1, "eval_batch_size": 16}
    train(config)
    source = tmp_path / "run/final/model.pt"
    export_encoder(source, tmp_path / "encoder.pt")
    encoder = load_encoder(tmp_path / "encoder.pt")
    assert encoder(torch.randn(1, 20, 10, 200)).shape == (1, 200, 16)
    config["resume"] = str(tmp_path / "run/last")
    train(config)
    assert json.loads((tmp_path / "run/COMPLETED.json").read_text())["steps"] == 2
