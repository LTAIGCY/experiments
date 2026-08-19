import os
import json
import time
import copy
import glob
import re
import shutil
import subprocess
from urllib import request

COMFYUI_API = "http://127.0.0.1:8188/prompt"
COMFYUI_VIEW = "http://127.0.0.1:8188/view"
COMFYUI_HISTORY = "http://127.0.0.1:8188/history"

COMFY_INPUT_ROOT = "/path/to/reference_images"
COMFY_OUTPUT_ROOT = "/path/to/ComfyUI/output"

WAN_DIR = "/path/to/Wan2.1"
CKPT_DIR = "/path/to/Wan2.1/models/Wan2.1-I2V-14B-720P"

FIRSTFRAME_ROOT = "/path/to/datasets/firstframes_ablation/img2img_woc"
VIDEO_ROOT = "/path/to/datasets/gen_videos_pilot/ablation/img2img_woc"

NUM_IMAGES = 40

CONDITIONS = [
    {
        "name": "snowy_offroad",
        "api_json": "/path/to/repository/records/actual_runs/snowy_offroad_woc_40_api.json",
        "firstframe_prefix": "snowy_offroad_woc",
        "video_prefix": "Wan2.1_snowy_offroad_woc",
        "seed_base": 1001000,
        "prompt": """Start from the given first frame. Generate a realistic first-person off-road driving video in a snowy off-road winter condition. The camera must move steadily forward along the visible snowy off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, and overall scene geometry. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, people, animals, or other vehicles should appear. The video must maintain strong appearance consistency with the provided first frame, especially the overall color tone, brightness, contrast, snow-covered road surface, roadside vegetation, trees, and cloudy overcast winter lighting. Do not introduce large color deviation from the first frame. The road is a realistic snowy off-road trail with compacted snow, shallow tire tracks, partially exposed dirt texture, snow-covered grass, bushes, tree branches, and surrounding ground. The road must remain clearly visible and drivable. Maintain realistic outdoor lighting, natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change."""
    },
    {
        "name": "foggy_offroad",
        "api_json": "/path/to/repository/records/actual_runs/foggy_offroad_woc_40_api.json",
        "firstframe_prefix": "foggy_offroad_woc",
        "video_prefix": "Wan2.1_foggy_offroad_woc",
        "seed_base": 1002000,
        "prompt": """Start from the given first frame. Generate a realistic first-person off-road driving video in extremely heavy fog. The camera must move steadily forward along the visible off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, overall terrain geometry, and original road surface appearance. The road material, ground texture, and terrain structure should remain unchanged from the first frame. Dense white-gray fog dominates the scene. Visibility is very low, and the distant road, distant trees, and far background are heavily obscured by fog. The foreground road must remain recognizable and drivable. Maintain strong appearance consistency with the provided first frame, including overall color tone, low-contrast foggy lighting, heavy mist, and scene structure. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, people, animals, or other vehicles should appear. Do not introduce large color deviation from the first frame. Maintain natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change."""
    },
    {
        "name": "dusty_sandy",
        "api_json": "/path/to/repository/records/actual_runs/dusty_sandy_track_woc_40_api.json",
        "firstframe_prefix": "dusty_sandy_woc",
        "video_prefix": "Wan2.1_dusty_sandy_woc",
        "seed_base": 1003000,
        "prompt": """Start from the given first frame. Generate a realistic first-person off-road driving video. The camera moves steadily forward along the visible road with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside structure, vegetation distribution, and overall scene geometry. The ego vehicle remains invisible. The scene keeps advancing naturally forward rather than pulling away from the camera. Maintain realistic outdoor lighting, natural motion, high temporal consistency, photorealistic appearance, and no abrupt scene change. The road is a dry dusty sandy dirt track with loose pale sand, small gravel, visible tire ruts, dry roadside vegetation, and light dust."""
    },
    {
        "name": "rainy_muddy",
        "api_json": "/path/to/repository/records/actual_runs/rainy_muddy_woc_40_api.json",
        "firstframe_prefix": "rainy_muddy_woc",
        "video_prefix": "Wan2.1_rainy_muddy_woc",
        "seed_base": 1004000,
        "prompt": """Start from the given first frame. Generate a realistic first-person off-road driving video in a rainy muddy condition. The camera must move steadily forward along the visible muddy off-road trail with smooth continuous motion at a slow-to-moderate speed. The viewpoint remains stable, centered, and always faces forward. Preserve the input road layout, vanishing direction, roadside vegetation, scene composition, and overall scene geometry. The ego vehicle remains invisible. No hood, windshield, dashboard, steering wheel, rear-view mirror, windshield wiper, or other vehicles should appear. The video must maintain strong appearance consistency with the provided first frame, especially the overall color tone, brightness, contrast, wet muddy road surface, vegetation, and cloudy overcast lighting. Do not introduce large color deviation from the first frame. The road is a realistic rainy muddy off-road trail with wet dirt, shallow puddles, muddy tire tracks, dark wet soil, and damp roadside vegetation. The road must remain clearly visible and drivable. Maintain realistic outdoor lighting, natural forward motion, high temporal consistency, photorealistic appearance, and no abrupt scene change."""
    },
]


def check_comfyui():
    try:
        with request.urlopen("http://127.0.0.1:8188/system_stats", timeout=5) as resp:
            resp.read()
        print("[OK] ComfyUI is running.")
    except Exception as e:
        raise RuntimeError("ComfyUI is not running. Start ComfyUI before running this script.") from e


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_raw_images():
    expected = [os.path.join(COMFY_INPUT_ROOT, f"raw_{i:03d}.png") for i in range(NUM_IMAGES)]
    if all(os.path.exists(p) for p in expected):
        return expected

    files = []
    for pat in ["raw_*.png", "raw*.png", "raw_*.jpg", "raw*.jpg", "raw_*.jpeg", "raw*.jpeg"]:
        files.extend(glob.glob(os.path.join(COMFY_INPUT_ROOT, pat)))

    files = sorted(set(files), key=natural_key)
    if len(files) < NUM_IMAGES:
        raise FileNotFoundError(
            f"Found only {len(files)} raw images; {NUM_IMAGES} are required. Confirm that raw_000.png through raw_039.png exist in {COMFY_INPUT_ROOT}."
        )
    return files[:NUM_IMAGES]


def load_api(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_load_image_node(prompt):
    for node_id, node in prompt.items():
        if node.get("class_type") == "LoadImage" and "image" in node.get("inputs", {}):
            return node_id
    raise RuntimeError("No LoadImage node was found in the API workflow.")


def find_save_image_node(prompt):
    for node_id, node in prompt.items():
        if node.get("class_type") == "SaveImage" and "filename_prefix" in node.get("inputs", {}):
            return node_id
    raise RuntimeError("No SaveImage node was found in the API workflow.")


def queue_prompt(prompt):
    data = json.dumps({"prompt": prompt}).encode("utf-8")
    req = request.Request(COMFYUI_API, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req) as resp:
        return json.loads(resp.read())


def get_history(prompt_id):
    with request.urlopen(f"{COMFYUI_HISTORY}/{prompt_id}") as resp:
        return json.loads(resp.read())


def wait_until_done(prompt_id, timeout=1800):
    start = time.time()
    while True:
        hist = get_history(prompt_id)
        if prompt_id in hist:
            return hist[prompt_id]
        if time.time() - start > timeout:
            raise TimeoutError(f"ComfyUI job timed out: {prompt_id}")
        time.sleep(2)


def first_image_from_history(hist):
    outputs = hist.get("outputs", {})
    for _, node_output in outputs.items():
        imgs = node_output.get("images", [])
        if imgs:
            return imgs[0]
    return None


def download_comfy_image(im, save_path):
    filename = im["filename"]
    subfolder = im.get("subfolder", "")
    folder_type = im.get("type", "output")
    url = COMFYUI_VIEW + f"?filename={filename}&subfolder={subfolder}&type={folder_type}"
    with request.urlopen(url) as resp, open(save_path, "wb") as f:
        f.write(resp.read())


def make_firstframes_for_condition(cond, raw_images):
    name = cond["name"]
    api_json = cond["api_json"]
    prefix = cond["firstframe_prefix"]

    if not os.path.exists(api_json):
        raise FileNotFoundError(f"API workflow file not found: {api_json}")

    final_dir = os.path.join(FIRSTFRAME_ROOT, f"{name}_40_firstframes_v1")
    raw_save_dir = os.path.join(COMFY_OUTPUT_ROOT, f"{name}_woc_40_v1")
    os.makedirs(final_dir, exist_ok=True)
    os.makedirs(raw_save_dir, exist_ok=True)

    base_prompt = load_api(api_json)
    load_node = find_load_image_node(base_prompt)
    save_node = find_save_image_node(base_prompt)

    generated = 0
    skipped = 0
    failed = 0

    print("=" * 100)
    print(f"[FIRSTFRAMES] {name}")
    print(f"[API] {api_json}")
    print(f"[OUT] {final_dir}")

    for idx, img_abs in enumerate(raw_images):
        img_name = os.path.basename(img_abs)
        out_name = f"{prefix}_{idx:03d}.png"
        final_path = os.path.join(final_dir, out_name)

        if os.path.exists(final_path):
            print(f"[SKIP] {out_name}")
            skipped += 1
            continue

        prompt = copy.deepcopy(base_prompt)
        prompt[load_node]["inputs"]["image"] = img_name
        prompt[save_node]["inputs"]["filename_prefix"] = f"{prefix}_tmp_{idx:03d}"

        print("-" * 100)
        print(f"[{idx+1}/40] ComfyUI input: {img_name}")
        print(f"target: {out_name}")

        try:
            res = queue_prompt(prompt)
            prompt_id = res["prompt_id"]
            print("prompt_id:", prompt_id)

            hist = wait_until_done(prompt_id)
            im = first_image_from_history(hist)
            if im is None:
                print(f"[ERROR] no image output: {idx:03d}")
                failed += 1
                continue

            raw_path = os.path.join(raw_save_dir, out_name)
            download_comfy_image(im, raw_path)
            shutil.copy2(raw_path, final_path)

            print("[DONE]", final_path)
            generated += 1
        except Exception as e:
            print(f"[ERROR] firstframe {name} {idx:03d}: {e}")
            failed += 1

    print("=" * 100)
    print(f"[FIRSTFRAME SUMMARY] {name}")
    print("Generated:", generated)
    print("Skipped  :", skipped)
    print("Failed   :", failed)
    print("Dir      :", final_dir)

    return final_dir


def run_wan_for_condition(cond, firstframe_dir):
    name = cond["name"]
    prefix = cond["firstframe_prefix"]
    video_prefix = cond["video_prefix"]
    prompt = cond["prompt"]
    seed_base = cond["seed_base"]

    out_dir = os.path.join(VIDEO_ROOT, f"{name}_3s_from_firstframes_v1")
    os.makedirs(out_dir, exist_ok=True)

    prompt_file = os.path.join(out_dir, f"{video_prefix}_prompt_used.txt")
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(prompt)

    generated = 0
    skipped = 0
    failed = 0

    print("=" * 100)
    print(f"[WAN2.1 VIDEO] {name}")
    print(f"[INPUT] {firstframe_dir}")
    print(f"[OUT] {out_dir}")

    for idx in range(NUM_IMAGES):
        i = f"{idx:03d}"
        img = os.path.join(firstframe_dir, f"{prefix}_{i}.png")
        save = os.path.join(out_dir, f"{video_prefix}_{i}_3s.mp4")
        seed = seed_base + idx

        print("-" * 100)
        print(f"[{idx+1}/40] Wan2.1 input: {img}")
        print(f"output: {save}")

        if not os.path.exists(img):
            print("[ERROR] missing firstframe:", img)
            failed += 1
            continue

        if os.path.exists(save):
            print("[SKIP] already exists:", save)
            skipped += 1
            continue

        cmd = [
            "python", "generate.py",
            "--task", "i2v-14B",
            "--size", "1280*720",
            "--frame_num", "49",
            "--ckpt_dir", CKPT_DIR,
            "--offload_model", "True",
            "--ulysses_size", "1",
            "--ring_size", "1",
            "--image", img,
            "--prompt", prompt,
            "--save_file", save,
            "--sample_solver", "unipc",
            "--sample_steps", "20",
            "--sample_shift", "5.0",
            "--sample_guide_scale", "5.0",
            "--base_seed", str(seed),
        ]

        try:
            subprocess.run(cmd, cwd=WAN_DIR, check=True)
            if os.path.exists(save):
                print("[DONE]", save)
                generated += 1
            else:
                print("[ERROR] command finished but output missing.")
                failed += 1
        except Exception as e:
            print(f"[ERROR] Wan2.1 failed {name} {i}: {e}")
            failed += 1

    print("=" * 100)
    print(f"[WAN SUMMARY] {name}")
    print("Generated:", generated)
    print("Skipped  :", skipped)
    print("Failed   :", failed)
    print("Dir      :", out_dir)

    return out_dir


def zip_dir(out_dir, zip_path):
    print("=" * 100)
    print("[ZIP]", out_dir)
    print("[ZIP PATH]", zip_path)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    os.chdir(os.path.dirname(out_dir))
    subprocess.run(["zip", "-r", zip_path, os.path.basename(out_dir)], check=True)
    subprocess.run(["ls", "-lh", zip_path], check=False)


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    check_comfyui()
    raw_images = find_raw_images()

    print("[RAW IMAGE COUNT]", len(raw_images))
    print("[FIRST RAW]", raw_images[0])
    print("[LAST RAW ]", raw_images[-1])

    for cond in CONDITIONS:
        firstframe_dir = make_firstframes_for_condition(cond, raw_images)

        firstframe_count = len(glob.glob(os.path.join(firstframe_dir, "*.png")))
        if firstframe_count < NUM_IMAGES:
            print(f"[WARNING] {cond['name']} firstframes only {firstframe_count}/40, still continue to Wan2.1 with existing files.")

        video_dir = run_wan_for_condition(cond, firstframe_dir)

        zip_path = f"/path/to/workspace/{cond['video_prefix']}_40_videos_3s_from_firstframes_v1.zip"
        zip_dir(video_dir, zip_path)

    print("=" * 100)
    print("[ALL DONE] 4 conditions, 160 videos.")
    print("Final zip files:")
    for cond in CONDITIONS:
        zip_path = f"/path/to/workspace/{cond['video_prefix']}_40_videos_3s_from_firstframes_v1.zip"
        if os.path.exists(zip_path):
            subprocess.run(["ls", "-lh", zip_path], check=False)


if __name__ == "__main__":
    main()
