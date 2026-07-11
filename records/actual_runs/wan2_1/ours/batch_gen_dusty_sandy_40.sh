#!/usr/bin/env bash
set -e

ROOT=/path/to/workspace
WAN=$ROOT/research_workspace/Wan2.1
CKPT=$WAN/models/Wan2.1-I2V-14B-720P

FIRST=$ROOT/datasets/firstframes/dusty_sandy_track
OUT=$ROOT/datasets/gen_videos_pilot/ours/dusty_sandy_track_v1

mkdir -p "$OUT"
cd "$WAN"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PROMPT="Start from the given first frame. Generate a realistic first-person off-road driving video. The camera moves steadily forward along the visible road with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside structure, vegetation distribution, and overall scene geometry. The ego vehicle remains invisible. The scene keeps advancing naturally forward rather than pulling away from the camera. Maintain realistic outdoor lighting, natural motion, high temporal consistency, photorealistic appearance, and no scene change. The road is a dry dusty sandy dirt track with loose pale sand, small gravel, visible tire ruts, dry roadside vegetation, and light dust."

NEG="镜头晃动，色调艳丽，过曝，静止，细节模糊不清，模糊，虚焦，失焦，噪点过多，画质差，低清晰度，低分辨率，压缩伪影，JPEG压缩残留，马赛克，涂抹感，塑料感，油画感，卡通，动漫，插画，风格化，画作，画面不真实，过度锐化，过度平滑，细节丢失，整体发灰，最差质量，低质量，丑陋的，残缺的，畸形的，毁容的，形态畸形的肢体，手指融合，多余的手指，画得不好的手部，画得不好的脸部，杂乱的背景，背景人很多，行人，人，动物，车辆，汽车，其他车辆，前车，来车，停着的车，车头，车前盖，引擎盖，挡风玻璃，雨刷器，雨刮器，挡风玻璃雨刷器，方向盘，仪表盘，后视镜，车内视角，驾驶舱视角，第一人称车舱视角，第三人称视角，外部跟拍视角，航拍视角，鸟瞰视角，倒车，后退，向后运动，反向运动，相机向后移动，镜头向后移动，场景向后移动，背景向后缩小，道路缩小，树木缩小，远景后退，场景后撤，镜头固定不动，相机静止，画面静止，固定镜头，静止镜头，不运动，大幅左右晃动，剧烈横向摇晃，强烈抖动，突然平移，快速横移，左右乱晃，镜头乱晃，突然加速，运动速度过快，前进速度过快，冲得太快，跳帧，闪烁，画面切换，场景突变，突然变成城市道路，沥青公路，柏油路，水泥路，建筑物过多，室内场景"

for n in $(seq 0 39); do
    i=$(printf "%03d" "$n")

    IMG="$FIRST/dusty_sandy_track_${i}.png"
    SAVE="$OUT/ours_dusty_sandy_track_${i}.mp4"

    echo "======================================"
    echo "Generating dusty_sandy_track ${i}"
    echo "Input : $IMG"
    echo "Output: $SAVE"
    echo "======================================"

    if [ ! -f "$IMG" ]; then
        echo "ERROR: missing input image: $IMG"
        continue
    fi

    if [ -f "$SAVE" ]; then
        echo "Skip existing video: $SAVE"
        continue
    fi

    python generate.py \
        --task i2v-14B \
        --size 1280*720 \
        --ckpt_dir "$CKPT" \
        --image "$IMG" \
        --prompt "$PROMPT" \
        --sample_steps 20 \
        --offload_model True \
        --save_file "$SAVE"

    echo "Finished dusty_sandy_track ${i}"
done

echo "All dusty_sandy_track videos finished."
find "$OUT" -name "*.mp4" | sort
