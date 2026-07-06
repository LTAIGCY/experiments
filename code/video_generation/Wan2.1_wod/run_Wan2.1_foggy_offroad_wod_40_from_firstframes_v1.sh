#!/bin/bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WAN_DIR="/root/autodl-tmp/AI_Experiments/Wan2.1"
CKPT_DIR="/root/autodl-tmp/AI_Experiments/Wan2.1/models/Wan2.1-I2V-14B-720P"
INPUT_DIR="/root/autodl-tmp/datasets/firstframes/foggy_offroad_wod_40_firstframes_v1"
OUT_DIR="/root/autodl-tmp/datasets/gen_videos_pilot/ablation/img2img_wod/foggy_offroad_3s_from_firstframes_v1"

mkdir -p "$OUT_DIR"

PROMPT=$(cat <<'PROMPTTXT'
Start from the given first frame. Generate a realistic first-person off-road driving video in extremely heavy fog. The camera must move steadily forward along the visible off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, overall terrain geometry, and original road surface appearance. The road material, ground texture, and terrain structure should remain unchanged from the first frame. Dense white-gray fog dominates the scene. Visibility is very low, and the distant road, distant trees, and far background are heavily obscured by fog. The foreground road must remain recognizable and drivable. Maintain strong appearance consistency with the provided first frame, including overall color tone, low-contrast foggy lighting, heavy mist, and scene structure. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, people, animals, or other vehicles should appear. Do not introduce large color deviation from the first frame. Maintain natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change.
PROMPTTXT
)

printf "%s\n" "$PROMPT" > "$OUT_DIR/Wan2.1_foggy_offroad_wod_prompt_used.txt"

cd "$WAN_DIR" || exit 1

GENERATED=0
FAILED=0
TOTAL=40

for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")
    IMG="$INPUT_DIR/foggy_offroad_wod_${i}.png"
    SAVE="$OUT_DIR/Wan2.1_foggy_offroad_wod_${i}_3s.mp4"
    SEED=$((997000 + n))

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
echo "All Wan2.1 foggy_offroad_wod videos finished."
echo "Generated: $GENERATED"
echo "Failed   : $FAILED"
echo "Output   : $OUT_DIR"
