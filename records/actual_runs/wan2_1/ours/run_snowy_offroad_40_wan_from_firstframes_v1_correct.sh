#!/usr/bin/env bash
set -e

WAN_DIR="/path/to/Wan2.1"
CKPT_DIR="/path/to/Wan2.1/models/Wan2.1-I2V-14B-720P"

FIRSTFRAME_DIR="/path/to/datasets/firstframes/snowy_offroad_40_firstframes_v1"
OUT_DIR="/path/to/datasets/gen_videos_pilot/ours/snowy_offroad_3s_from_firstframes_v1_correct"

mkdir -p "$OUT_DIR"

PROMPT='Start from the given first frame. Generate a realistic first-person off-road driving video in a snowy off-road winter condition. The camera must move steadily forward along the visible snowy off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, and overall scene geometry. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, people, animals, or other vehicles should appear. The video must maintain strong appearance consistency with the provided first frame, especially the overall color tone, brightness, contrast, snow-covered road surface, roadside vegetation, trees, and cloudy overcast winter lighting. Do not introduce large color deviation from the first frame. The road is a realistic snowy off-road trail with compacted snow, shallow tire tracks, partially exposed dirt texture, snow-covered grass, bushes, tree branches, and surrounding ground. The road must remain clearly visible and drivable. Maintain realistic outdoor lighting, natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change.'

cd "$WAN_DIR"

echo "=============================================="
echo "Start snowy_offroad Wan2.1 batch generation"
echo "Firstframe dir: $FIRSTFRAME_DIR"
echo "Output dir:     $OUT_DIR"
echo "=============================================="

TOTAL=40
GENERATED=0
FAILED=0

for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")

    IMG="$FIRSTFRAME_DIR/snowy_offroad_${i}.png"
    SAVE="$OUT_DIR/ours_snowy_offroad_${i}_3s.mp4"
    SEED=$((223456 + n))

    echo ""
    echo "=============================================="
    echo "[$((n+1))/$TOTAL] snowy_offroad_${i}"
    echo "Input:  $IMG"
    echo "Output: $SAVE"
    echo "Seed:   $SEED"
    echo "=============================================="

    if [ ! -f "$IMG" ]; then
        echo "[ERROR] missing input image: $IMG"
        FAILED=$((FAILED+1))
        continue
    fi

    if [ -f "$SAVE" ]; then
        echo "[SKIP] output already exists: $SAVE"
        GENERATED=$((GENERATED+1))
        continue
    fi

    python generate.py \
        --task i2v-14B \
        --size "1280*720" \
        --frame_num 49 \
        --ckpt_dir "$CKPT_DIR" \
        --offload_model False \
        --ulysses_size 1 \
        --ring_size 1 \
        --image "$IMG" \
        --prompt "$PROMPT" \
        --save_file "$SAVE" \
        --sample_solver unipc \
        --sample_steps 20 \
        --sample_shift 5.0 \
        --sample_guide_scale 5.0 \
        --base_seed "$SEED"

    if [ -f "$SAVE" ]; then
        echo "[DONE] generated: $SAVE"
        GENERATED=$((GENERATED+1))
    else
        echo "[ERROR] failed to generate: $SAVE"
        FAILED=$((FAILED+1))
    fi
done

echo ""
echo "=============================================="
echo "All snowy_offroad videos finished."
echo "Total planned: $TOTAL"
echo "Generated:     $GENERATED"
echo "Failed:        $FAILED"
echo "Output dir:    $OUT_DIR"
echo "End time:      $(date)"
echo "=============================================="

find "$OUT_DIR" -maxdepth 1 -name "*.mp4" | sort
