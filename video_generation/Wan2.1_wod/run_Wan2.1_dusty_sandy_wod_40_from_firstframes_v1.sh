#!/bin/bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WAN_DIR="/root/autodl-tmp/AI_Experiments/Wan2.1"
CKPT_DIR="/root/autodl-tmp/AI_Experiments/Wan2.1/models/Wan2.1-I2V-14B-720P"
INPUT_DIR="/root/autodl-tmp/datasets/firstframes/dusty_sandy_wod_40_firstframes_v1"
OUT_DIR="/root/autodl-tmp/datasets/gen_videos_pilot/ablation/img2img_wod/dusty_sandy_3s_from_firstframes_v1"

mkdir -p "$OUT_DIR"

PROMPT=$(cat <<'PROMPTTXT'
Start from the given first frame. Generate a realistic first-person off-road driving video. The camera moves steadily forward along the visible road with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside structure, vegetation distribution, and overall scene geometry. The ego vehicle remains invisible. The scene keeps advancing naturally forward rather than pulling away from the camera. Maintain realistic outdoor lighting, natural motion, high temporal consistency, photorealistic appearance, and no abrupt scene change. The road is a dry dusty sandy dirt track with loose pale sand, small gravel, visible tire ruts, dry roadside vegetation, and light dust.
PROMPTTXT
)

printf "%s\n" "$PROMPT" > "$OUT_DIR/Wan2.1_dusty_sandy_wod_prompt_used.txt"

cd "$WAN_DIR" || exit 1

GENERATED=0
FAILED=0
TOTAL=40

for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")
    IMG="$INPUT_DIR/dusty_sandy_wod_${i}.png"
    SAVE="$OUT_DIR/Wan2.1_dusty_sandy_wod_${i}_3s.mp4"
    SEED=$((998000 + n))

    echo "=================================================="
    echo "[$((n+1))/$TOTAL] processing: $IMG"
    echo "output: $SAVE"

    if [ ! -f "$IMG" ]; then
        echo "[ERROR] missing input image: $IMG"
        FAILED=$((FAILED+1))
        continue
    fi

    if [ -f "$SAVE" ]; then
        echo "[SKIP] already exists: $SAVE"
        GENERATED=$((GENERATED+1))
        continue
    fi

    if python generate.py \
        --task i2v-14B \
        --size "1280*720" \
        --frame_num 49 \
        --ckpt_dir "$CKPT_DIR" \
        --offload_model True \
        --ulysses_size 1 \
        --ring_size 1 \
        --image "$IMG" \
        --prompt "$PROMPT" \
        --save_file "$SAVE" \
        --sample_solver unipc \
        --sample_steps 20 \
        --sample_shift 5.0 \
        --sample_guide_scale 5.0 \
        --base_seed "$SEED"; then

        if [ -f "$SAVE" ]; then
            echo "[DONE] $SAVE"
            GENERATED=$((GENERATED+1))
        else
            echo "[ERROR] command finished but file not found: $SAVE"
            FAILED=$((FAILED+1))
        fi
    else
        echo "[ERROR] Wan2.1 failed on $IMG"
        FAILED=$((FAILED+1))
    fi
done

echo "=================================================="
echo "All Wan2.1 dusty_sandy_wod videos finished."
echo "Generated: $GENERATED"
echo "Failed   : $FAILED"
echo "Output   : $OUT_DIR"
