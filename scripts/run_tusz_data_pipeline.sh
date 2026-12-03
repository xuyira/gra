#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_tusz_data_pipeline.sh TUSZ_EDF_ROOT WORK_ROOT PARTITION \
    [PREPROCESS_WORKERS] [CEREBRA_DEVICE] [TRAIN_CALIBRATION]

PARTITION is train, dev, or eval. TUSZ dev is written as manifest split val;
TUSZ eval is written as manifest split test. TRAIN_CALIBRATION is required for
dev/eval and must be the calibration fitted by the train run.

Examples:
  bash scripts/run_tusz_data_pipeline.sh \
    /data/TUSZ/v2.0.6/edf /data/derived/tusz_train train 16 cuda:0

  bash scripts/run_tusz_data_pipeline.sh \
    /data/TUSZ/v2.0.6/edf /data/derived/tusz_dev dev 16 cuda:0 \
    /data/derived/tusz_train/config/qa_calibration.tusz_train.json

For compatibility, the older train-only form is also accepted:
  run_tusz_data_pipeline.sh TUSZ_EDF_ROOT WORK_ROOT \
    [PREPROCESS_WORKERS] [CEREBRA_DEVICE]

Completed subject H5 files, numerical feature files, summaries, rule QA,
CerebraGloss JSON/PNG pairs, and final manifests are reused on restart.
EOF
}

if [[ $# -lt 2 || $# -gt 6 ]]; then
  usage >&2
  exit 2
fi

EDF_ROOT=$1
WORK_ROOT=$2
if [[ ${3:-} == train || ${3:-} == dev || ${3:-} == eval ]]; then
  PARTITION=$3
  PREPROCESS_WORKERS=${4:-8}
  CEREBRA_DEVICE=${5:-cuda:0}
  TRAIN_CALIBRATION=${6:-}
else
  if [[ $# -gt 4 ]]; then
    usage >&2
    exit 2
  fi
  PARTITION=train
  PREPROCESS_WORKERS=${3:-8}
  CEREBRA_DEVICE=${4:-cuda:0}
  TRAIN_CALIBRATION=
fi

case "$PARTITION" in
  train) MANIFEST_SPLIT=train ;;
  dev) MANIFEST_SPLIT=val ;;
  eval) MANIFEST_SPLIT=test ;;
  *)
    echo "Unsupported TUSZ partition: $PARTITION" >&2
    exit 2
    ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GRA_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
EEGCAP_ROOT="$GRA_ROOT/EEG-Captioner"
CEREBRA_ENGINE="$GRA_ROOT/CerebraGloss/DataEngine"
CEREBRA_ADAPTER="$CEREBRA_ENGINE/cerebragloss_pipeline.py"
CEREBRA_CHECKPOINT="$CEREBRA_ENGINE/checkpoints/model.pkl"

EEGCAP_BIN=${EEGCAP_BIN:-eeg-captioner}
CEREBRA_PYTHON=${CEREBRA_PYTHON:-python}

PROCESSED_ROOT="$WORK_ROOT/processed"
FEATURES_ROOT="$WORK_ROOT/features"
SUMMARIES_ROOT="$WORK_ROOT/summaries"
CEREBRA_ROOT="$WORK_ROOT/cerebragloss"
LOCAL_CALIBRATION="$WORK_ROOT/config/qa_calibration.tusz_train.json"
RULE_QA_PATH="$WORK_ROOT/annotations/signal_rule_qa.jsonl"
RULE_QA_METADATA="$WORK_ROOT/annotations/signal_rule_qa.metadata.json"
MANIFEST_ROOT="$WORK_ROOT/manifests"
STAGE2_PATH="$MANIFEST_ROOT/stage2_eeg_projector.$MANIFEST_SPLIT.jsonl"
STAGE3_PATH="$MANIFEST_ROOT/stage3_multimodal_sft.$MANIFEST_SPLIT.jsonl"
STAGE_METADATA="$MANIFEST_ROOT/stage_manifests.$MANIFEST_SPLIT.metadata.json"

if [[ "$PARTITION" == train ]]; then
  CALIBRATION_PATH=$LOCAL_CALIBRATION
else
  CALIBRATION_PATH=$TRAIN_CALIBRATION
  if [[ -z "$CALIBRATION_PATH" || ! -f "$CALIBRATION_PATH" ]]; then
    echo "dev/eval require the existing train calibration as argument 6" >&2
    exit 1
  fi
fi

if [[ ! -d "$EDF_ROOT/$PARTITION" ]]; then
  echo "TUSZ partition does not exist: $EDF_ROOT/$PARTITION" >&2
  exit 1
fi
if ! command -v "$EEGCAP_BIN" >/dev/null 2>&1; then
  echo "EEG-Captioner command is unavailable: $EEGCAP_BIN" >&2
  exit 1
fi
if ! command -v "$CEREBRA_PYTHON" >/dev/null 2>&1; then
  echo "CerebraGloss Python is unavailable: $CEREBRA_PYTHON" >&2
  exit 1
fi
if [[ ! -f "$CEREBRA_ADAPTER" ]]; then
  echo "Missing shared-H5 CerebraGloss adapter: $CEREBRA_ADAPTER" >&2
  exit 1
fi
if [[ ! -f "$CEREBRA_CHECKPOINT" ]]; then
  echo "Missing CerebraGloss YOLO checkpoint: $CEREBRA_CHECKPOINT" >&2
  exit 1
fi

mkdir -p \
  "$PROCESSED_ROOT" \
  "$FEATURES_ROOT" \
  "$SUMMARIES_ROOT" \
  "$CEREBRA_ROOT" \
  "$(dirname "$LOCAL_CALIBRATION")" \
  "$(dirname "$RULE_QA_PATH")" \
  "$MANIFEST_ROOT"

echo "[1/7] Preprocessing TUSZ $PARTITION to shared 19-channel, 10-second H5 windows"
cd "$EEGCAP_ROOT"
"$EEGCAP_BIN" preprocess \
  --edf-root "$EDF_ROOT" \
  --partition "$PARTITION" \
  --output "$PROCESSED_ROOT" \
  --workers "$PREPROCESS_WORKERS" \
  --resume

echo '[2/7] Extracting EEG-Captioner numerical signal features'
"$EEGCAP_BIN" features \
  --config "$EEGCAP_ROOT/configs/features.yaml" \
  --input-root "$PROCESSED_ROOT" \
  --output-root "$FEATURES_ROOT" \
  --disable-source-network

echo '[3/7] Rendering numerical feature summaries'
"$EEGCAP_BIN" summaries \
  --input-glob "$FEATURES_ROOT/*.h5" \
  --output-dir "$SUMMARIES_ROOT"

if [[ "$PARTITION" == train ]]; then
  if [[ -f "$CALIBRATION_PATH" ]]; then
    echo '[4/7] Reusing the existing train rule-QA calibration'
  else
    echo '[4/7] Fitting the four rule-QA thresholds on TUSZ train only'
    "$EEGCAP_BIN" fit-qa-calibration \
      --features-root "$FEATURES_ROOT" \
      --processed-root "$PROCESSED_ROOT" \
      --output "$CALIBRATION_PATH"
  fi
else
  echo "[4/7] Reusing frozen TUSZ train calibration for $PARTITION"
fi

if [[ -f "$RULE_QA_PATH" && -f "$RULE_QA_METADATA" ]]; then
  echo '[5/7] Reusing completed signal-property and seizure-presence rule QA'
else
  echo '[5/7] Exporting signal-property and seizure-presence rule QA'
  "$EEGCAP_BIN" rule-qa \
    --processed "$PROCESSED_ROOT" \
    --summaries "$SUMMARIES_ROOT" \
    --calibration "$CALIBRATION_PATH" \
    --output "$RULE_QA_PATH"
fi

echo '[6/7] Running CerebraGloss waveform, artifact, background, plot, and rule-caption pipeline'
cd "$CEREBRA_ENGINE"
"$CEREBRA_PYTHON" "$CEREBRA_ADAPTER" \
  --h5-root "$PROCESSED_ROOT" \
  --output-dir "$CEREBRA_ROOT" \
  --device "$CEREBRA_DEVICE" \
  --resume

if [[ -f "$STAGE2_PATH" && -f "$STAGE3_PATH" && -f "$STAGE_METADATA" ]]; then
  echo '[7/7] Reusing completed Stage-2 and Stage-3 training manifests'
elif [[ -e "$STAGE2_PATH" || -e "$STAGE3_PATH" || -e "$STAGE_METADATA" ]]; then
  echo "Incomplete final manifest set under $MANIFEST_ROOT; do not overwrite it automatically" >&2
  exit 1
else
  echo '[7/7] Building separate Stage-2 EEG-QA and Stage-3 EEG+image training manifests'
  cd "$EEGCAP_ROOT"
  "$EEGCAP_BIN" stage-manifests \
    --split "$MANIFEST_SPLIT" \
    --rule-qa "$RULE_QA_PATH" \
    --cerebragloss-root "$CEREBRA_ROOT" \
    --output-dir "$MANIFEST_ROOT"
fi

echo "Pipeline completed for TUSZ $PARTITION -> $MANIFEST_SPLIT."
echo "Processed H5:       $PROCESSED_ROOT"
echo "Signal features:    $FEATURES_ROOT"
echo "Signal summaries:   $SUMMARIES_ROOT"
echo "Frozen calibration: $CALIBRATION_PATH"
echo "Signal rule QA:      $RULE_QA_PATH"
echo "CerebraGloss data:   $CEREBRA_ROOT"
echo "Training manifests:  $MANIFEST_ROOT"
