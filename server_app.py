import os
import base64
import io
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure working directory is project root
root = os.path.dirname(os.path.abspath(__file__))
os.chdir(root)

# Import heavy modules after env prepared by launch.py
import modules.config
import modules.core as core
import modules.default_pipeline as pipeline
import modules.flags as flags
from modules.private_logger import log


class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    image_number: int = 1
    aspect_ratio: Optional[str] = None  # e.g. "1024×1024"
    performance: Optional[str] = None   # one of flags.Performance values
    sampler: Optional[str] = None       # from flags.sampler_list
    scheduler: Optional[str] = None     # from flags.scheduler_list
    seed: Optional[int] = None
    return_images: bool = True          # if False, return saved file paths


app = FastAPI(title="Fooocus API", version="1.0.0")

# Static frontend
static_dir = os.path.join(root, "web")
if not os.path.isdir(static_dir):
    os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


def ensure_pipeline_ready(
    base_model_name: Optional[str] = None,
    refiner_model_name: Optional[str] = None,
    vae_name: Optional[str] = None,
    clip_skip: Optional[int] = None,
):
    if base_model_name is None:
        base_model_name = modules.config.default_base_model_name
    if refiner_model_name is None:
        refiner_model_name = modules.config.default_refiner_model_name
    if vae_name is None:
        vae_name = modules.config.default_vae
    if clip_skip is None:
        clip_skip = modules.config.default_clip_skip
    pipeline.refresh_everything(
        refiner_model_name=refiner_model_name,
        base_model_name=base_model_name,
        loras=[],
        base_model_additional_loras=[],
        use_synthetic_refiner=False,
        vae_name=vae_name,
    )
    pipeline.set_clip_skip(clip_skip)


def encode_texts(positive: List[str], negative: List[str]):
    c = pipeline.clip_encode(texts=positive, pool_top_k=len(positive))
    if len(negative) == 0 or abs(float(modules.config.default_cfg_scale) - 1.0) < 1e-4:
        uc = pipeline.clone_cond(c)
    else:
        uc = pipeline.clip_encode(texts=negative, pool_top_k=len(negative))
    return c, uc


def image_to_base64(img_array) -> str:
    from PIL import Image
    if hasattr(img_array, "shape"):
        image = Image.fromarray(img_array)
    else:
        # assume path
        image = Image.open(img_array)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/generate")
def generate(req: GenerateRequest):
    performance = req.performance or modules.config.default_performance
    try:
        perf = flags.Performance(performance)
    except Exception:
        perf = flags.Performance(modules.config.default_performance)

    steps = perf.steps()
    sampler_name = req.sampler or modules.config.default_sampler
    scheduler_name = req.scheduler or modules.config.default_scheduler
    cfg_scale = modules.config.default_cfg_scale
    sharpness = modules.config.default_sample_sharpness

    if req.aspect_ratio is None:
        aspect = modules.config.default_aspect_ratio
    else:
        aspect = req.aspect_ratio
    width, height = aspect.replace('×', ' ').split(' ')[:2]
    width, height = int(width), int(height)

    ensure_pipeline_ready()

    positive = [req.prompt] if (req.prompt or "").strip() != "" else [""]
    negative = [req.negative_prompt] if (req.negative_prompt or "").strip() != "" else []
    c, uc = encode_texts(positive, negative)

    images = []
    outputs = []

    for i in range(max(1, int(req.image_number))):
        image_seed = req.seed if isinstance(req.seed, int) else modules.config.default_image_seed
        imgs = pipeline.process_diffusion(
            positive_cond=c,
            negative_cond=uc,
            steps=steps,
            switch=int(round(steps * modules.config.default_refiner_switch)),
            width=width,
            height=height,
            image_seed=image_seed + i,
            callback=None,
            sampler_name=sampler_name,
            scheduler_name=scheduler_name,
            latent=None,
            denoise=1.0,
            tiled=False,
            cfg_scale=cfg_scale,
            refiner_swap_method=flags.refiner_swap_method,
            disable_preview=True,
        )

        d = [
            ("Prompt", "prompt", req.prompt),
            ("Negative Prompt", "negative_prompt", req.negative_prompt or ""),
            ("Performance", "performance", perf.value),
            ("Steps", "steps", steps),
            ("Resolution", "resolution", str((width, height))),
            ("Guidance Scale", "guidance_scale", cfg_scale),
            ("Sharpness", "sharpness", sharpness),
            ("Sampler", "sampler", sampler_name),
            ("Scheduler", "scheduler", scheduler_name),
            ("Seed", "seed", str(image_seed + i)),
        ]

        for x in imgs:
            out_path = log(x, d, output_format=modules.config.default_output_format)
            outputs.append(out_path)
            if req.return_images:
                images.append(f"data:image/png;base64,{image_to_base64(out_path)}")

    if req.return_images:
        return JSONResponse({"images": images, "count": len(images)})
    return JSONResponse({"paths": outputs, "count": len(outputs)})


# Root HTML (served by StaticFiles). Provide simple fallback for dev.
@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    index_path = os.path.join(static_dir, "index.html")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<html><body><h1>Fooocus API</h1><p>POST /api/generate</p></body></html>")


