import torch
from diffusers import FluxPipeline
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
img = pipe("cinematic portrait, soft window light", guidance_scale=0.0, num_inference_steps=6, height=768, width=512).images[0]
img.save("quick_flux.png")
print("wrote quick_flux.png")
