import os
import random
import tempfile

import torch
from cog import BasePredictor, Input, Path as CogPath
from PIL import Image as PILImage

from cgtaylor import setup_cgtaylor, tracker
from weights import REPOS, ensure_weights

VARIANT = os.environ.get("MODEL_VARIANT", "t2v")
DEFAULT_NEG = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

RESOLUTIONS = {
    "16:9": [(1280, 720), (1920, 1088), (720, 400), (432, 240)],
    "9:16": [(720, 1280), (608, 1088), (400, 720), (240, 432)],
    "1:1": [(1024, 1024), (720, 720), (432, 432), (256, 256)],
}


def auto_resolution(w: int, h: int):
    ar = w / h
    key = "16:9" if 1.5 < ar < 2.0 else "9:16" if 0.5 < ar < 0.67 else "1:1"
    area = w * h
    best = RESOLUTIONS[key][-1]
    for rw, rh in RESOLUTIONS[key]:
        ra = rw * rh
        if ra <= area * 2:
            best = (rw, rh)
            break
        if ra <= area * 4:
            best = (rw, rh)
    return best


def resize_center_crop(image, tw: int, th: int):
    tw, th = (tw // 16) * 16, (th // 16) * 16
    ow, oh = image.size
    if ow / oh > tw / th:
        sw, sh = int(ow * th / oh), th
    else:
        sw, sh = tw, int(oh * tw / ow)
    img = image.resize((sw, sh), PILImage.Resampling.LANCZOS)
    left = (sw - tw) // 2
    top = (sh - th) // 2
    return img.crop((left, top, left + tw, top + th))


def save_video_pyav(frames, fps=16, crf=23, preset="faster"):
    import av

    if frames.ndim == 5:
        frames = frames[0]
    if frames.shape[0] == 3:
        frames = frames.permute(1, 2, 3, 0)
    elif frames.shape[1] == 3:
        frames = frames.permute(0, 2, 3, 1)
    if frames.dtype != torch.uint8:
        if frames.min() >= -1 and frames.max() <= 1:
            if frames.min() >= 0:
                frames = (frames * 255).to(torch.uint8)
            else:
                frames = ((frames + 1) * 127.5).to(torch.uint8)
        else:
            frames = torch.clamp(frames, 0, 255).to(torch.uint8)
    video_np = frames.detach().cpu().numpy()
    _, h, w, _ = video_np.shape
    out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    container = av.open(out, "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": str(crf), "preset": preset}
    for f in video_np:
        for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return out


class Predictor(BasePredictor):
    def setup(self):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        try:
            import flash_attn  # noqa: F401
            torch.backends.cuda.enable_flash_sdp(True)
        except ImportError:
            pass

        from diffusers import WanImageToVideoPipeline, WanPipeline
        from diffusers.quantizers import PipelineQuantizationConfig

        repo = REPOS[VARIANT]
        ckpt = ensure_weights(repo)

        quant = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": torch.bfloat16,
                "bnb_4bit_quant_type": "nf4",
            },
            components_to_quantize=["transformer", "transformer_2"],
        )
        cls = WanImageToVideoPipeline if VARIANT == "i2v" else WanPipeline
        self.pipeline = cls.from_pretrained(
            str(ckpt), torch_dtype=torch.bfloat16, quantization_config=quant,
            use_safetensors=True, low_cpu_mem_usage=True,
        ).to("cuda")
        self.pipeline.enable_attention_slicing(slice_size="auto")
        if hasattr(self.pipeline, "enable_vae_slicing"):
            self.pipeline.enable_vae_slicing()

        if os.environ.get("COMPILE") == "1":
            torch._dynamo.config.capture_dynamic_output_shape_ops = True
            for name in ("transformer", "transformer_2"):
                tf = getattr(self.pipeline, name, None)
                if tf is not None:
                    tf.compile_repeated_blocks(fullgraph=True)

    def predict(
        self,
        prompt: str = Input(description="Text prompt"),
        negative_prompt: str = Input(default=DEFAULT_NEG),
        image: CogPath = Input(default=None, description="Input image (i2v only, ignored for t2v)"),
        num_frames: int = Input(default=81, ge=1, le=81),
        resolution: str = Input(
            default="auto" if VARIANT == "i2v" else "480x480",
            description="WxH, or 'auto' (i2v: derive from image aspect)",
        ),
        steps: int = Input(default=27, ge=1, le=100),
        guidance: float = Input(default=3.5 if VARIANT == "i2v" else 4.0, ge=1.0, le=20.0),
        boundary_ratio: float = Input(default=0.8, ge=0.0, le=1.0),
        seed: int = Input(default=None),
        fps: int = Input(default=16, ge=8, le=30),
        cgtaylor: bool = Input(default=True, description="CG-Taylor acceleration (~1.3x)"),
        cgtaylor_threshold: float = Input(default=0.04, ge=0.001, le=1.0),
    ) -> CogPath:
        seed = seed if seed is not None else random.randint(0, 1_000_000)
        tracker.cgtaylor_enabled_for_current_request = cgtaylor
        if cgtaylor:
            setup_cgtaylor(self.pipeline, threshold=cgtaylor_threshold)
            tracker.reset()
            for name in ("transformer", "transformer_2"):
                tf = getattr(self.pipeline, name, None)
                if tf is not None and hasattr(tf, "_cgtaylor_wrapper"):
                    tf._cgtaylor_wrapper.reset_state()

        input_image = None
        if VARIANT == "i2v":
            if image is None:
                raise ValueError("image required for i2v")
            input_image = PILImage.open(str(image)).convert("RGB")

        if resolution == "auto":
            if input_image is None:
                width, height = 480, 480
            else:
                width, height = auto_resolution(*input_image.size)
        else:
            w, h = resolution.lower().split("x")
            width, height = (int(w) // 16) * 16, (int(h) // 16) * 16

        if input_image is not None:
            input_image = resize_center_crop(input_image, width, height)
            width, height = input_image.size

        self.pipeline.boundary_ratio = boundary_ratio
        generator = torch.Generator(device="cuda").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
            output_type="pt",
        )
        if input_image is not None:
            kwargs["image"] = input_image

        with torch.inference_mode():
            result = self.pipeline(**kwargs)
        frames = result.frames[0]

        if cgtaylor:
            for name in ("transformer", "transformer_2"):
                tf = getattr(self.pipeline, name, None)
                if tf is not None and hasattr(tf, "_cgtaylor_wrapper"):
                    print(f"cgtaylor {name}: {tf._cgtaylor_wrapper.get_stats()}")

        return CogPath(save_video_pyav(frames, fps=fps))
