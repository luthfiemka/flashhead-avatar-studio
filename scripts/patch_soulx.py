#!/usr/bin/env python3
import os
import re
from pathlib import Path

SOULX_HOME = Path(os.environ.get("SOULX_HOME", "/opt/SoulX-FlashHead"))
MODELS_DIR = os.environ.get("MODELS_DIR", "/workspace/models")

CPU_HANDLER_PATH = SOULX_HOME / "flash_head" / "utils" / "cpu_face_handler.py"
FACECROP_PATH = SOULX_HOME / "flash_head" / "utils" / "facecrop.py"
GRADIO_PATH = SOULX_HOME / "gradio_app.py"
PIPELINE_PATH = SOULX_HOME / "flash_head" / "src" / "pipeline" / "flash_head_pipeline.py"
INFER_CONFIG_PATH = SOULX_HOME / "flash_head" / "configs" / "infer_params.yaml"
GENERATE_VIDEO_PATH = SOULX_HOME / "generate_video.py"

CPU_HANDLER_CODE = """import os
import cv2
import numpy as np
from typing import Tuple, List


class CPUFaceHandler:
    \"\"\"OpenCV-based face detector with DNN fallback.\"\"\"

    def __init__(self, model_selection: int = 1, min_detection_confidence: float = 0.0):
        del model_selection
        del min_detection_confidence

        repo_root = os.environ.get(\"SOULX_HOME\", \"/opt/SoulX-FlashHead\")
        proto = os.path.join(repo_root, \"deploy.prototxt\")
        caffe = os.path.join(repo_root, \"res10_300x300_ssd_iter_140000.caffemodel\")

        self.use_dnn = False
        self.use_haar = False

        import urllib.request

        if not os.path.exists(proto):
            try:
                urllib.request.urlretrieve(
                    \"https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt\",
                    proto,
                )
            except Exception:
                pass

        if not os.path.exists(caffe):
            try:
                urllib.request.urlretrieve(
                    \"https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel\",
                    caffe,
                )
            except Exception:
                pass

        if os.path.exists(proto) and os.path.exists(caffe):
            self.net = cv2.dnn.readNetFromCaffe(proto, caffe)
            self.use_dnn = True
        else:
            cascade_path = cv2.data.haarcascades + \"haarcascade_frontalface_default.xml\"
            self.cascade = cv2.CascadeClassifier(cascade_path)
            self.use_haar = True

    def detect(self, image: np.ndarray) -> Tuple[List, List]:
        bboxs, scores = [], []
        img_h, img_w = image.shape[:2]

        if self.use_dnn:
            blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.net.setInput(blob)
            detections = self.net.forward()
            for i in range(detections.shape[2]):
                confidence = float(detections[0, 0, i, 2])
                if confidence > 0.5:
                    x1 = detections[0, 0, i, 3]
                    y1 = detections[0, 0, i, 4]
                    x2 = detections[0, 0, i, 5]
                    y2 = detections[0, 0, i, 6]
                    bboxs.append([float(x1), float(y1), float(x2), float(y2)])
                    scores.append(confidence)

        elif self.use_haar:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            for x, y, w, h in faces:
                bboxs.append([x / img_w, y / img_h, (x + w) / img_w, (y + h) / img_h])
                scores.append(1.0)

        return bboxs, scores

    def __call__(self, image: np.ndarray) -> Tuple[List, List]:
        return self.detect(image)
"""

COMPOSITE_FUNC = """

def _composite_to_original(video_path, original_image_path):
    import cv2
    import json
    import subprocess

    output_mode = os.getenv("SOULX_OUTPUT_MODE", "crop_1080")
    square_size = int(os.getenv("SOULX_OUTPUT_SIZE", "1080"))
    video_crf = str(os.getenv("SOULX_OUTPUT_CRF", "15"))
    video_preset = os.getenv("SOULX_OUTPUT_PRESET", "slow")
    audio_bitrate = os.getenv("SOULX_OUTPUT_AUDIO_BITRATE", "192k")

    def _run(cmd):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            logger.error(f"ffmpeg failed: {' '.join(cmd)}")
            logger.error(proc.stderr[-1200:])
            return False
        return True

    def _encode_hq(input_video, output_video, vf=None, audio_from=None):
        cmd = ["ffmpeg", "-y", "-i", input_video]
        if audio_from is not None and audio_from != input_video:
            cmd += ["-i", audio_from]
        if vf:
            cmd += ["-vf", vf]
        cmd += [
            "-c:v", "libx264",
            "-preset", video_preset,
            "-crf", video_crf,
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
        ]
        if audio_from is not None and audio_from != input_video:
            cmd += [
                "-c:a", "aac",
                "-b:a", audio_bitrate,
                "-map", "0:v",
                "-map", "1:a",
                "-shortest",
            ]
        else:
            cmd += ["-c:a", "aac", "-b:a", audio_bitrate]
        cmd += ["-movflags", "+faststart", output_video]
        return _run(cmd)

    if output_mode == "crop_1080":
        output_path = video_path.replace(".mp4", f"_crop{square_size}_hq.mp4")
        vf = f"scale={square_size}:{square_size}:flags=lanczos,format=yuv420p"
        if _encode_hq(video_path, output_path, vf=vf):
            os.replace(output_path, video_path)
        return video_path

    bbox_file = "/tmp/_flashhead_crop_bbox.json"
    orig = cv2.imread(original_image_path)
    if output_mode == "face_composite" and orig is not None and os.path.exists(bbox_file):
        orig_img_h, orig_img_w = orig.shape[:2]
        with open(bbox_file, "r", encoding="utf-8") as f:
            crop_data = json.load(f)
        crop_x1, crop_y1, crop_x2, crop_y2 = crop_data["bbox"]
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        output_path = video_path.replace(".mp4", "_ar.mp4")
        out = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (orig_img_w, orig_img_h),
        )
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            resized = cv2.resize(frame, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4)
            canvas = orig.copy()
            canvas[crop_y1:crop_y2, crop_x1:crop_x2] = resized
            out.write(canvas)
        cap.release()
        out.release()
    else:
        output_path = video_path.replace(".mp4", f"_crop{square_size}_hq.mp4")
        vf = f"scale={square_size}:{square_size}:flags=lanczos,format=yuv420p"
        if _encode_hq(video_path, output_path, vf=vf):
            os.replace(output_path, video_path)
            return video_path
        return video_path

    if os.path.exists(bbox_file):
        try:
            os.remove(bbox_file)
        except OSError:
            pass

    final_path = output_path.replace(".mp4", "_final.mp4")
    _encode_hq(output_path, final_path, audio_from=video_path)

    if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
        os.replace(final_path, video_path)
        if os.path.exists(output_path):
            os.remove(output_path)
        return video_path

    if os.path.exists(output_path):
        os.replace(output_path, video_path)

    return video_path
"""


def patch_cpu_handler() -> None:
    CPU_HANDLER_PATH.write_text(CPU_HANDLER_CODE, encoding="utf-8")


def patch_facecrop() -> None:
    code = FACECROP_PATH.read_text(encoding="utf-8")

    if "_LAST_CROP_BBOX" not in code:
        code = code.replace("import os", "import os\nimport json\n\n_LAST_CROP_BBOX = None")

    target = "    crop_face = face_image.crop(scaled_bbox)"
    if target in code and "_flashhead_crop_bbox.json" not in code:
        replacement = (
            "    global _LAST_CROP_BBOX\n"
            "    _LAST_CROP_BBOX = scaled_bbox + [img_w, img_h]\n"
            "    try:\n"
            "        with open(\"/tmp/_flashhead_crop_bbox.json\", \"w\", encoding=\"utf-8\") as _bf:\n"
            "            json.dump({\"bbox\": scaled_bbox, \"img_w\": img_w, \"img_h\": img_h}, _bf)\n"
            "    except Exception:\n"
            "        pass\n"
            "    crop_face = face_image.crop(scaled_bbox)"
        )
        code = code.replace(target, replacement)

    FACECROP_PATH.write_text(code, encoding="utf-8")


def patch_gradio() -> None:
    code = GRADIO_PATH.read_text(encoding="utf-8")
    # Repair bad literal newline markers from older patcher versions.
    code = code.replace("\\n# Gradio Interface Definition", "\n# Gradio Interface Definition")
    code = code.replace("\\nif __name__ == \"__main__\":", "\nif __name__ == \"__main__\":")
    code = code.replace(
        'with gr.Blocks(title="SoulX-FlashHead Video Generator", theme=gr.themes.Soft()) as app:',
        'with gr.Blocks(title=BRAND_TITLE) as app:',
    )
    code = code.replace(
        'with gr.Blocks(title="SoulX-FlashHead Video Generator") as app:',
        'with gr.Blocks(title=BRAND_TITLE) as app:',
    )

    if "DEFAULT_MODELS_DIR" not in code:
        code = code.replace(
            "from loguru import logger\n",
            "from loguru import logger\n\n"
            "DEFAULT_MODELS_DIR = os.getenv(\"MODELS_DIR\", \"/workspace/models\")\n"
            "DEFAULT_CKPT_DIR = os.path.join(DEFAULT_MODELS_DIR, \"SoulX-FlashHead-1_3B\")\n"
            "DEFAULT_WAV2VEC_DIR = os.path.join(DEFAULT_MODELS_DIR, \"wav2vec2-base-960h\")\n"
            "BRAND_TITLE = os.getenv(\"BRAND\", \"FlashHead Avatar Studio\")\n"
            "TOOL_DESCRIPTION = os.getenv(\"TOOL_DESCRIPTION\", \"A high-quality talking avatar generator based on SoulX-FlashHead.\")\n"
            "DEFAULT_USE_FACE_CROP = os.getenv(\"SOULX_USE_FACE_CROP_DEFAULT\", \"1\") == \"1\"\n",
        )

    if "BRAND_TITLE = os.getenv(\"BRAND\"" not in code:
        code = code.replace(
            "DEFAULT_WAV2VEC_DIR = os.path.join(DEFAULT_MODELS_DIR, \"wav2vec2-base-960h\")\n",
            "DEFAULT_WAV2VEC_DIR = os.path.join(DEFAULT_MODELS_DIR, \"wav2vec2-base-960h\")\n"
            "BRAND_TITLE = os.getenv(\"BRAND\", \"FlashHead Avatar Studio\")\n"
            "TOOL_DESCRIPTION = os.getenv(\"TOOL_DESCRIPTION\", \"A high-quality talking avatar generator based on SoulX-FlashHead.\")\n"
            "DEFAULT_USE_FACE_CROP = os.getenv(\"SOULX_USE_FACE_CROP_DEFAULT\", \"1\") == \"1\"\n",
        )

    if "torch.backends.cuda.matmul.allow_tf32" not in code:
        code = code.replace(
            "loaded_model_type = None\n",
            "loaded_model_type = None\n\n"
            "if torch.cuda.is_available():\n"
            "    torch.backends.cuda.matmul.allow_tf32 = True\n"
            "    torch.backends.cudnn.allow_tf32 = True\n"
            "    torch.backends.cudnn.benchmark = True\n"
            "    torch.set_float32_matmul_precision(\"high\")\n",
        )

    code = code.replace('value="models/SoulX-FlashHead-1_3B",', "value=DEFAULT_CKPT_DIR,")
    code = code.replace('value="models/wav2vec2-base-960h",', "value=DEFAULT_WAV2VEC_DIR,")
    code = code.replace('value="lite",', 'value="pro",')
    code = code.replace('gr.Markdown("# ⚡ SoulX-FlashHead Video Generator")', 'gr.Markdown(f"# ⚡ {BRAND_TITLE}")')
    code = code.replace(
        'gr.Markdown("Upload an image and an audio file to generate a talking head video.")',
        "gr.Markdown(TOOL_DESCRIPTION)",
    )

    # Fix upstream bug: dispatch passes seed/use_face_crop in wrong order for multi-GPU mode.
    code = code.replace(
        "return run_multi_gpu_inference(gpu_ids, ckpt, wav2vec, model_type, img, audio, enc_mode, seed, use_face_crop)",
        "return run_multi_gpu_inference(gpu_ids, ckpt, wav2vec, model_type, img, audio, enc_mode, use_face_crop, seed)",
    )

    # Pass --use_face_crop only when enabled.
    # argparse type=bool treats any non-empty string (including 'False') as True.
    if "cmd += [\"--use_face_crop\", \"True\"]" not in code:
        old_cmd_block = (
            "        \"--audio_encode_mode\", audio_encode_mode,\n"
            "        \"--use_face_crop\", str(use_face_crop),\n"
            "        \"--base_seed\", str(int(seed)),\n"
            "        \"--save_file\", save_path,\n"
            "    ]"
        )
        new_cmd_block = (
            "        \"--audio_encode_mode\", audio_encode_mode,\n"
            "        \"--base_seed\", str(int(seed)),\n"
            "        \"--save_file\", save_path,\n"
            "    ]\n"
            "    if use_face_crop:\n"
            "        cmd += [\"--use_face_crop\", \"True\"]"
        )
        if old_cmd_block in code:
            code = code.replace(old_cmd_block, new_cmd_block)

    code = re.sub(
        r"(use_face_crop_input\s*=\s*gr\.Checkbox\([^)]*?)value\s*=\s*(True|False)",
        r"\1value=DEFAULT_USE_FACE_CROP",
        code,
        flags=re.DOTALL,
    )

    # Disable queue/predict API exposure even when Gradio routes are reachable.
    def _patch_queue(match: re.Match) -> str:
        args = match.group(1).strip()
        if "api_open" in args:
            return match.group(0)
        if not args:
            return "app.queue(api_open=False)"
        return f"app.queue({args}, api_open=False)"

    code = re.sub(r"app\.queue\(([^)]*)\)", _patch_queue, code)

    if "_composite_to_original(final_video_path, cond_image)" not in code:
        old_single = "    logger.info(f\"Saved to {final_video_path}\")\n    \n    return final_video_path"
        new_single = (
            "    logger.info(f\"Saved to {final_video_path}\")\n"
            "    try:\n"
            "        final_video_path = _composite_to_original(final_video_path, cond_image)\n"
            "    except Exception as e:\n"
            "        logger.error(f\"Composite post-process failed: {e}\")\n"
            "    return final_video_path"
        )
        if old_single in code:
            code = code.replace(old_single, new_single)

    if "_composite_to_original(save_path, cond_image)" not in code:
        old_multi = (
            "    if os.path.exists(save_path):\n"
            "        return save_path\n"
            "    else:\n"
            "        raise gr.Error(\"Output video file was not found. Check terminal logs for errors.\")"
        )
        new_multi = (
            "    if os.path.exists(save_path):\n"
            "        try:\n"
            "            save_path = _composite_to_original(save_path, cond_image)\n"
            "        except Exception as e:\n"
            "            logger.error(f\"Composite post-process failed: {e}\")\n"
            "        return save_path\n"
            "    else:\n"
            "        raise gr.Error(\"Output video file was not found. Check terminal logs for errors.\")"
        )
        if old_multi in code:
            code = code.replace(old_multi, new_multi)

    if "def _composite_to_original" not in code and "# Gradio Interface Definition" in code:
        code = code.replace("# Gradio Interface Definition", COMPOSITE_FUNC + "\n# Gradio Interface Definition")

    launch_snippet = (
        "if __name__ == \"__main__\":\n"
        "    app.launch(\n"
        "        server_name=os.getenv(\"GRADIO_SERVER_NAME\", \"0.0.0.0\"),\n"
        "        server_port=int(os.getenv(\"GRADIO_SERVER_PORT\", \"7860\")),\n"
        "        auth=(\n"
        "            os.getenv(\"GRADIO_LOGIN_USER\", \"admin\"),\n"
        "            os.getenv(\"GRADIO_LOGIN_PASSWORD\", \"change-me\"),\n"
        "        ),\n"
        "        auth_message=os.getenv(\n"
        "            \"GRADIO_AUTH_MESSAGE\",\n"
        "            \"Login required to access FlashHead Avatar Studio.\",\n"
        "        ),\n"
        "        share=False,\n"
        "    )"
    )

    if re.search(r'if __name__ == "__main__":', code):
        code = re.sub(
            r'if __name__ == "__main__":[\s\S]*$',
            launch_snippet + "\n",
            code,
        )
    else:
        code = code.rstrip() + "\n\n" + launch_snippet + "\n"

    GRADIO_PATH.write_text(code, encoding="utf-8")


def patch_pipeline() -> None:
    code = PIPELINE_PATH.read_text(encoding="utf-8")
    old_block = (
        "# compile models to speedup inference\n"
        "COMPILE_MODEL = True\n"
        "COMPILE_VAE = True\n"
        "# use parallel vae to speedup decode/encode, only support WanVAE\n"
        "USE_PARALLEL_VAE = True\n"
    )
    new_block = (
        "# compile can improve long-run throughput, but first-run warmup can be very slow.\n"
        "COMPILE_MODEL = os.getenv(\"SOULX_COMPILE_MODEL\", \"0\") == \"1\"\n"
        "COMPILE_VAE = os.getenv(\"SOULX_COMPILE_VAE\", \"0\") == \"1\"\n"
        "# use parallel vae to speedup decode/encode, only support WanVAE\n"
        "USE_PARALLEL_VAE = os.getenv(\"SOULX_USE_PARALLEL_VAE\", \"1\") == \"1\"\n"
    )
    if old_block in code:
        code = code.replace(old_block, new_block)
    else:
        # Fallback if upstream code changes formatting.
        code = re.sub(
            r"# compile models to speedup inference[\s\S]*?USE_PARALLEL_VAE\s*=\s*True\s*\n",
            new_block,
            code,
            count=1,
        )
    PIPELINE_PATH.write_text(code, encoding="utf-8")


def patch_generate_video() -> None:
    code = GENERATE_VIDEO_PATH.read_text(encoding="utf-8")
    if "dist.barrier(device_ids=[rank])" not in code:
        code = re.sub(
            r"if world_size > 1:\n\s*dist\.barrier\(\)\n\s*dist\.destroy_process_group\(\)",
            "if world_size > 1:\n"
            "        try:\n"
            "            dist.barrier(device_ids=[rank])\n"
            "        except TypeError:\n"
            "            dist.barrier()\n"
            "        dist.destroy_process_group()",
            code,
            count=1,
        )
    GENERATE_VIDEO_PATH.write_text(code, encoding="utf-8")


def patch_infer_config() -> None:
    code = INFER_CONFIG_PATH.read_text(encoding="utf-8")
    target_fps = os.getenv("SOULX_TARGET_FPS", "30").strip() or "30"
    code = re.sub(r"(?m)^tgt_fps:\s*\d+\s*$", f"tgt_fps: {target_fps}", code)
    INFER_CONFIG_PATH.write_text(code, encoding="utf-8")


def main() -> int:
    required = [CPU_HANDLER_PATH, FACECROP_PATH, GRADIO_PATH, PIPELINE_PATH, INFER_CONFIG_PATH, GENERATE_VIDEO_PATH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing required files:")
        for item in missing:
            print(f"- {item}")
        return 1

    patch_cpu_handler()
    patch_facecrop()
    patch_gradio()
    patch_pipeline()
    patch_generate_video()
    patch_infer_config()

    print(f"Patched SoulX at {SOULX_HOME}")
    print(f"Default model directory: {MODELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
