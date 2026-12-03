"""Lazy imports keep help and data-only commands independent of LLM dependencies."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="eeg-captioner")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "preprocess",
        help="TUSZ EDF -> shared standard-19 10-second H5 segments in microvolts",
    )
    p.add_argument("--edf-root", required=True); p.add_argument("--output", required=True)
    p.add_argument(
        "--partition",
        help="Optional single partition below EDF_ROOT, for example train",
    )
    p.add_argument("--workers", type=int, default=1); p.add_argument("--max-subjects", type=int)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip subject H5 files already published by an earlier run",
    )
    p = sub.add_parser("features", help="Extract early/middle/last numerical features", add_help=False)
    p = sub.add_parser("summaries", help="Render numerical summaries", add_help=False)
    p = sub.add_parser("source-artifacts", help="Build optional MNE source-space artifacts")
    p.add_argument("--config", required=True)
    p = sub.add_parser("annotate", help="Numerical summaries -> API-generated captions")
    for name in ("summaries", "output", "base-url", "model"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--api-key-env", default="EEG_CAPTION_API_KEY"); p.add_argument("--limit", type=int)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--compact-input", action="store_true")
    p = sub.add_parser("verify-captions", help="Verify original caption archive hashes and counts")
    p.add_argument("--captions", required=True)
    p = sub.add_parser("prepare", help="Build portable manifest and 25 QA labels")
    for name in ("processed", "summaries", "captions", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--numeric-only", action="store_true"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calibration")
    p = sub.add_parser(
        "rule-qa",
        help="Export deterministic EEG signal-property QA without captions or an LLM",
    )
    p.add_argument("--processed", required=True)
    p.add_argument("--summaries", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--calibration")
    p = sub.add_parser(
        "fit-qa-calibration",
        help="Fit four rule-QA thresholds on TUSZ training feature H5 files",
    )
    p.add_argument("--features-root", required=True)
    p.add_argument("--processed-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base-calibration")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser(
        "encoder-manifest",
        help="Aggregate train/dev/eval rule QA into one-window 25-label rows",
    )
    p.add_argument("--train-qa", required=True)
    p.add_argument("--val-qa", required=True)
    p.add_argument("--test-qa", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--allow-incomplete-train-coverage", action="store_true")
    p = sub.add_parser(
        "stage-manifests",
        help="Build strict Stage-2 EEG-QA and Stage-3 EEG+image training JSONL",
    )
    p.add_argument("--split", required=True, choices=("train", "val", "test"))
    p.add_argument("--rule-qa", required=True)
    p.add_argument("--cerebragloss-root", required=True)
    p.add_argument("--output-dir", required=True)
    for command in ("train", "evaluate"):
        p = sub.add_parser(command); p.add_argument("--config", required=True)
    p = sub.add_parser("export", help="Export trusted research encoder and final adapter")
    p.add_argument("--encoder", required=True); p.add_argument("--adapter", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("export-encoder", help="Extract encoder from a trusted classifier checkpoint")
    p.add_argument("--source", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("infer", help="Caption or answer a question about one preprocessed segment")
    p.add_argument("--bundle", required=True); p.add_argument("--qwen-path", required=True)
    p.add_argument("--eeg-h5", required=True); p.add_argument("--trial", type=int, default=0, help="H5 segment row")
    p.add_argument("--start-sample", type=int, default=0); p.add_argument("--question")
    p.add_argument("--device", default="cuda"); p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=320)
    args, rest = parser.parse_known_args(argv)
    if args.command in {"features", "summaries"}:
        original = sys.argv
        try:
            sys.argv = ["eeg-captioner " + args.command, *rest]
            if args.command == "features":
                from .features.pipeline_runner import main as entry
            else:
                from .features.summary import main as entry
                if "--resume" not in rest:
                    sys.argv.append("--resume")
            entry()
        finally:
            sys.argv = original
        return
    if rest:
        parser.error("unrecognized arguments: " + " ".join(rest))
    if args.command == "preprocess":
        from .preprocessing.run import run
        run(
            args.edf_root,
            args.output,
            args.workers,
            args.max_subjects,
            partition=args.partition,
            resume=args.resume,
        )
    elif args.command == "source-artifacts":
        from .features.source_artifacts import build_source_artifacts
        from .io import load_config
        build_source_artifacts(load_config(args.config)["features"]["source_network"])
    elif args.command == "annotate":
        from .data.annotate import annotate
        annotate(args.summaries, args.output, args.base_url, args.model, args.api_key_env, args.limit,
                 args.temperature, args.max_tokens, args.compact_input)
    elif args.command == "verify-captions":
        from .data.captions import verify_captions
        print(json.dumps(verify_captions(args.captions)))
    elif args.command == "prepare":
        from .data.prepare import prepare
        print(prepare(
            args.processed,
            args.summaries,
            args.captions,
            args.output,
            not args.numeric_only,
            args.seed,
            args.calibration,
        ))
    elif args.command == "rule-qa":
        from .data.rule_qa import export_rule_qa
        print(json.dumps(export_rule_qa(
            args.processed,
            args.summaries,
            args.output,
            calibration_path=args.calibration,
        ), indent=2))
    elif args.command == "fit-qa-calibration":
        from .data.fit_calibration import fit_rule_calibration
        print(json.dumps(fit_rule_calibration(
            args.features_root,
            args.processed_root,
            args.output,
            base_calibration=args.base_calibration,
            overwrite=args.overwrite,
        ), indent=2))
    elif args.command == "encoder-manifest":
        from .data.encoder_manifest import build_encoder_manifest
        print(json.dumps(build_encoder_manifest(
            args.train_qa,
            args.val_qa,
            args.test_qa,
            args.output,
            allow_incomplete_train_coverage=(
                args.allow_incomplete_train_coverage
            ),
        ), indent=2))
    elif args.command == "stage-manifests":
        from .data.stage_manifests import build_stage_manifests
        print(json.dumps(build_stage_manifests(
            args.split,
            args.rule_qa,
            args.cerebragloss_root,
            args.output_dir,
        ), indent=2))
    elif args.command in {"train", "evaluate"}:
        from .io import load_config
        config = load_config(args.config)
        if args.command == "train":
            from .training.engine import train
            train(config)
        else:
            from .evaluation.run import run
            print(json.dumps(run(config), indent=2))
    elif args.command == "export":
        from .export import export_bundle
        print(export_bundle(args.encoder, args.adapter, args.output))
    elif args.command == "export-encoder":
        from .models.checkpoint import export_encoder
        export_encoder(args.source, args.output)
    elif args.command == "infer":
        from .data.dataset import load_eeg
        from .models.language import Captioner, CAPTION_QUESTION
        bundle = Path(args.bundle)
        model = Captioner(args.qwen_path, bundle / "encoder.pt", bundle, args.device, args.dtype)
        eeg = load_eeg({"eeg_path": args.eeg_h5, "trial_index": args.trial, "start_sample": args.start_sample})
        print(model.generate(eeg, args.question or CAPTION_QUESTION, args.max_new_tokens)[0])

