import unittest
import sys
import os
import torch
from unittest.mock import MagicMock
from PIL import Image
import numpy as np

# Mock folder_paths before importing the node
sys.modules['folder_paths'] = MagicMock()
sys.modules['folder_paths'].get_input_directory.return_value = "."
# Mock get_annotated_filepath to just return the filename (assuming it's in current dir for test)
sys.modules['folder_paths'].get_annotated_filepath = lambda x: x 

# Add parent directory to path to import the node
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from image_upload_latent import ComfyImageLatentNode

class TestComfyImageLatentNode(unittest.TestCase):
    def setUp(self):
        self.node = ComfyImageLatentNode()
        # Mock VAE
        self.vae = MagicMock()
        # Mock encode to return a tensor of shape (B, 4, H//8, W//8)
        # Note: pixels shape is (B, H, W, C) based on our implementation
        def mock_encode(pixels):
            b, h, w, c = pixels.shape
            # Return shape (B, 4, H//8, W//8)
            return torch.zeros((b, 4, h//8, w//8))
        self.vae.encode.side_effect = mock_encode

    def test_create_empty_latent(self):
        """Test 'Create Empty Latent' mode."""
        width = 512
        height = 512
        batch_size = 2
        
        # Call process with mode="Create Empty Latent"
        # Other inputs are ignored but must be provided
        res = self.node.process(
            image=None, vae=self.vae, mode="Create Empty Latent", 
            upscale_method="bilinear", scale_factor=1.0, 
            width=width, height=height, batch_size=batch_size
        )
        
        latent = res[0]['samples']
        # Check shape: (B, 4, H//8, W//8)
        expected_shape = (batch_size, 4, height//8, width//8)
        self.assertEqual(latent.shape, expected_shape)
        self.assertEqual(latent.dtype, torch.float32)
        # Check all zeros
        self.assertTrue((latent == 0).all())

    def test_upload_and_upscale(self):
        """Test 'Upload & Upscale' mode."""
        # Create a dummy image file
        img_name = "test_image_temp.png"
        img_w, img_h = 100, 100
        img = Image.new('RGB', (img_w, img_h), color='blue')
        img.save(img_name)
        
        try:
            # Case 1: Scale factor 2.0
            scale_factor = 2.0
            res = self.node.process(
                image=img_name, vae=self.vae, mode="Upload & Upscale",
                upscale_method="bilinear", scale_factor=scale_factor,
                width=512, height=512, batch_size=1 # width/height ignored
            )
            
            latent = res[0]['samples']
            # Expected dimensions:
            # New W = 100 * 2.0 = 200
            # New H = 100 * 2.0 = 200
            # Latent W = 200 // 8 = 25
            # Latent H = 200 // 8 = 25
            expected_shape = (1, 4, 25, 25)
            self.assertEqual(latent.shape, expected_shape)
            
            # Case 2: Scale factor 0.5
            scale_factor = 0.5
            res = self.node.process(
                image=img_name, vae=self.vae, mode="Upload & Upscale",
                upscale_method="nearest-exact", scale_factor=scale_factor,
                width=512, height=512, batch_size=1
            )
            
            latent = res[0]['samples']
            # Expected dimensions:
            # New W = 100 * 0.5 = 50
            # New H = 100 * 0.5 = 50
            # Latent W = 50 // 8 = 6
            # Latent H = 50 // 8 = 6
            expected_shape = (1, 4, 6, 6)
            self.assertEqual(latent.shape, expected_shape)

        finally:
            # Cleanup
            if os.path.exists(img_name):
                os.remove(img_name)

    def test_file_size_validation(self):
        """Test file size limit validation."""
        # Create a large dummy file > 20MB
        # 21MB = 21 * 1024 * 1024 bytes
        large_file = "large_test_image.png"
        with open(large_file, "wb") as f:
            f.seek(21 * 1024 * 1024)
            f.write(b"\0")
            
        try:
            with self.assertRaises(ValueError) as cm:
                self.node.process(
                    image=large_file, vae=self.vae, mode="Upload & Upscale",
                    upscale_method="bilinear", scale_factor=1.0,
                    width=512, height=512, batch_size=1
                )
            self.assertIn("exceeds 20MB limit", str(cm.exception))
        finally:
            if os.path.exists(large_file):
                os.remove(large_file)

if __name__ == '__main__':
    unittest.main()
