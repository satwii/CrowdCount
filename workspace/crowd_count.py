import os
import torch
import cv2
import io
import numpy as np
from PIL import Image
from torchvision import transforms
from model import CSRNet

class CrowdCounter:
    def __init__(self, weights_path, device="cpu"):
        # 1. Dynamically set device based on Spark worker availability
        self.device = torch.device(device)
        
        # Initialize CSRNet Architecture
        # The checkpoint already contains the complete trained state. Avoid
        # downloading ImageNet VGG weights merely to overwrite them below.
        self.model = CSRNet(load_weights=True).to(self.device)
        
        # Load weights directly to the target device
        checkpoint = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.eval()

        # Transformation Logic
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, binary_data):
        # 1. Convert HDFS binary to Image
        pil_img = Image.open(io.BytesIO(binary_data)).convert('RGB')
        
        # 2. Convert to Numpy for OpenCV resizing
        frame = np.array(pil_img)
        
        # 3. Resize to standard CSRNet input dimensions
        frame = cv2.resize(frame, (1024, 768))

        # 4. Prepare for PyTorch and move TENSOR to GPU
        # .to(self.device) is critical here
        img_tensor = self.transform(frame).unsqueeze(0).to(self.device)

        # 5. Execute Forward Pass on GPU
        with torch.no_grad():
            density_map = self.model(img_tensor)

        # 6. Move result back to CPU for Spark to collect
        return int(density_map.sum().cpu().item())
