#!/usr/bin/env bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

FIRSTFRAME_DIR="/path/to/datasets/firstframes/rainy_muddy_40_firstframes_v2"
WAN_DIR="/path/to/Wan2.1"
CKPT_DIR="/path/to/Wan2.1/models/Wan2.1-I2V-14B-720P"

# 新输出目录，避免和前面旧视频冲突
OUT_DIR="/path/to/datasets/gen_videos_pilot/ours/rainy_muddy_3s_from_firstframes_v2_correct"

mkdir -p "$OUT_DIR"

echo "================================================"
echo "Rainy muddy video generation from correct v2 firstframes"
echo "Input firstframe dir : $FIRSTFRAME_DIR"
echo "Wan dir              : $WAN_DIR"
echo "Checkpoint dir       : $CKPT_DIR"
echo "Output video dir     : $OUT_DIR"
echo "================================================"

echo
echo "==== Step 1: 检查输入首帧目录 ===="
if [ ! -d "$FIRSTFRAME_DIR" ]; then
    echo "[ERROR] 找不到首帧目录: $FIRSTFRAME_DIR"
    exit 1
fi

echo "首帧数量："
find "$FIRSTFRAME_DIR" -maxdepth 1 -type f -name "rainy_muddy_*.png" | sort | wc -l

echo "前几张："
find "$FIRSTFRAME_DIR" -maxdepth 1 -type f -name "rainy_muddy_*.png" | sort | head

echo "后几张："
find "$FIRSTFRAME_DIR" -maxdepth 1 -type f -name "rainy_muddy_*.png" | sort | tail

echo
echo "==== Step 2: 检查 rainy_muddy_000.png ~ rainy_muddy_039.png 是否齐全 ===="
MISSING=0
for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")
    IMG="$FIRSTFRAME_DIR/rainy_muddy_${i}.png"
    if [ ! -f "$IMG" ]; then
        echo "[MISSING] $IMG"
        MISSING=$((MISSING+1))
    fi
done

if [ "$MISSING" -ne 0 ]; then
    echo "[ERROR] 缺少 $MISSING 张标准命名首帧。请先检查文件名。"
    exit 1
fi

echo "[OK] 40张标准命名首帧齐全。"

echo
echo "==== Step 3: 开始 Wan2.1 生成视频 ===="

PROMPT="Start from the given first frame. Generate a realistic first-person off-road driving video in a rainy muddy condition. The camera must move steadily forward along the visible muddy off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, and overall scene geometry. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, or other vehicles should appear. The video must maintain strong appearance consistency with the provided first frame, especially the overall color tone, brightness, contrast, wet muddy road surface, vegetation, and cloudy overcast lighting. Do not introduce large color deviation from the first frame. The road is a realistic rainy muddy off-road trail with wet dirt, shallow puddles, muddy tire tracks, dark wet soil, and damp roadside vegetation. The road must remain clearly visible and drivable. Maintain realistic outdoor lighting, natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change."

cd "$WAN_DIR" || exit 1

TOTAL=40
DONE=0
FAIL=0

for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")

    IMG="$FIRSTFRAME_DIR/rainy_muddy_${i}.png"
    SAVE="$OUT_DIR/ours_rainy_muddy_${i}_3s.mp4"
    SEED=$((2026061800 + n))

    echo
    echo "========================================"
    echo "Generating rainy_muddy ${i}"
    echo "Input : $IMG"
    echo "Output: $SAVE"
    echo "Seed  : $SEED"
    echo "========================================"

    if [ ! -f "$IMG" ]; then
        echo "[ERROR] missing input image: $IMG"
        FAIL=$((FAIL+1))
        continue
    fi

    # 删除新目录里的同名旧文件，确保真正重新生成
    rm -f "$SAVE"

    python generate.py \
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
        --base_seed "$SEED"

    if [ -f "$SAVE" ]; then
        echo "Finished rainy_muddy ${i}"
        DONE=$((DONE+1))
    else
        echo "[ERROR] output not found after generation: $SAVE"
        FAIL=$((FAIL+1))
    fi
done

echo
echo "========================================"
echo "All rainy_muddy videos finished."
echo "Total planned: $TOTAL"
echo "Generated     : $DONE"
echo "Failed        : $FAIL"
echo "Output dir    : $OUT_DIR"
echo "End time      : $(date)"
echo "========================================"

find "$OUT_DIR" -maxdepth 1 -type f -name "*.mp4" | sort
