from .image_upload_latent import ComfyImageLatentNode

NODE_CLASS_MAPPINGS = {
    "ComfyImageLatentNode": ComfyImageLatentNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyImageLatentNode": "Image Upload & Latent"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
