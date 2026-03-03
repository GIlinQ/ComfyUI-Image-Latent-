import os
import torch
import numpy as np
from PIL import Image, ImageOps
import folder_paths

class ComfyImageLatentNode:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
                "vae": ("VAE",),
                "mode": (["Upload & Upscale", "Create Empty Latent"],),
                "upscale_method": (["nearest-exact", "bilinear", "area", "bicubic", "lanczos"],),
                "scale_factor": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 8.0, "step": 0.1}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "process"
    CATEGORY = "image/custom"

    def process(self, image, vae, mode, upscale_method, scale_factor, width, height, batch_size):
        if mode == "Create Empty Latent":
            # Direct create empty latent mode
            # Standard SD latent shape: (batch_size, 4, height // 8, width // 8)
            latent_h = height // 8
            latent_w = width // 8
            latent = torch.zeros([batch_size, 4, latent_h, latent_w], dtype=torch.float32)
            return ({"samples": latent}, )
        
        else:
            # Upload and Upscale mode
            image_path = folder_paths.get_annotated_filepath(image)
            
            # Validate file size
            file_size_mb = os.path.getsize(image_path) / (1024 * 1024)
            if file_size_mb > 20:
                raise ValueError(f"Image file size exceeds 20MB limit: {file_size_mb:.2f}MB")
            
            # Load image
            img = Image.open(image_path)
            output_images = []
            
            # Handle EXIF orientation
            img = ImageOps.exif_transpose(img)
            
            # Convert to RGB if needed
            if img.mode == 'I':
                img = img.point(lambda i: i * (1 / 256)).convert('RGB')
            img = img.convert('RGB')
            
            # Convert to tensor (B, H, W, C) range [0, 1]
            image_tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None,]
            
            # Upscale
            if scale_factor != 1.0:
                # Permute to (B, C, H, W) for interpolate
                image_tensor = image_tensor.permute(0, 3, 1, 2)
                
                # Check method compatibility
                mode_map = {
                    "nearest-exact": "nearest",
                    "bilinear": "bilinear", 
                    "area": "area",
                    "bicubic": "bicubic",
                    "lanczos": "bicubic" # PyTorch interpolate doesn't support lanczos directly, usually map to bicubic or specialized implementation. 
                    # ComfyUI's common_upscale handles lanczos by using specialized implementation if available, 
                    # or standard PIL resize if using PIL. But here we are using torch.
                }
                
                # If using PIL for better quality upscaling (like Lanczos):
                if upscale_method == "lanczos":
                     # Use PIL for Lanczos
                     new_w = int(img.width * scale_factor)
                     new_h = int(img.height * scale_factor)
                     img = img.resize((new_w, new_h), resample=Image.LANCZOS)
                     image_tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None,]
                else:
                    # Use Torch interpolate
                    align_corners = False if upscale_method in ["nearest-exact", "area"] else True
                    # For nearest-exact, align_corners is not supported. For area, neither.
                    # PyTorch interpolate arguments vary by mode.
                    kwargs = {"mode": mode_map.get(upscale_method, "bilinear")}
                    if kwargs["mode"] not in ["nearest", "area"]:
                         kwargs["align_corners"] = False # or True? Comfy usually uses False for latent, but for pixels? 
                         # Actually standard Comfy UpscaleImage uses:
                         # return (comfy.utils.common_upscale(image, width, height, method, crop),)
                    
                    # Let's use Comfy's utility if possible, but I can't import it easily here without full env.
                    # I will implement standard torch interpolate.
                    if kwargs["mode"] == "nearest":
                         kwargs["mode"] = "nearest" # nearest-exact maps to nearest
                    
                    new_h = int(image_tensor.shape[2] * scale_factor)
                    new_w = int(image_tensor.shape[3] * scale_factor)
                    
                    image_tensor = torch.nn.functional.interpolate(image_tensor, size=(new_h, new_w), **kwargs)
                    # Permute back to (B, H, W, C)
                    image_tensor = image_tensor.permute(0, 2, 3, 1)

            # VAE Encode
            # vae.encode expects (B, H, W, C) or (B, C, H, W)?
            # Standard Comfy VAEEncode:
            # t = vae.encode(pixels[:,:,:,:3])
            # So it expects (B, H, W, C).
            
            # Ensure VAE input is correct format
            encoded = vae.encode(image_tensor[:,:,:,:3])
            
            return ({"samples": encoded}, )

    @classmethod
    def IS_CHANGED(s, image, vae, mode, upscale_method, scale_factor, width, height, batch_size):
        # Always update if mode is upload to ensure new file is processed?
        # Or standard behavior based on image hash.
        # If mode is "Create Empty Latent", depends on width/height/batch_size.
        if mode == "Create Empty Latent":
            return float("nan") # Always re-run? Or hash of dimensions.
        else:
            image_path = folder_paths.get_annotated_filepath(image)
            m = os.path.getmtime(image_path)
            return m
