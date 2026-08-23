import torch
import cv2
import numpy as np
from torchvision import transforms
# ASSUMPTION: You will submit model.py directly, so it's 'from model', not 'from csrnet.model'
try:
    from model import CSRNet
except ImportError:
    from csrnet.model import CSRNet # Fallback if you keep folder structure

class CrowdCounter:
    def __init__(self, weights_path):
        """
        Initialize the model only when this class is instantiated on the Worker.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CSRNet().to(self.device)
        
        # Load weights from the dynamic path provided by Spark
        checkpoint = torch.load(weights_path, map_location=self.device)
        
        # specific fix for DataParallel saving (removing 'module.' prefix if present)
        state_dict = checkpoint
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            
        new_state_dict = {}
        for k, v in state_dict.items():
            new_state_dict[k.replace("module.", "")] = v
            
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, frame_bytes):
        """
        Takes raw image bytes, converts to CV2 format, and predicts.
        """
        # 1. Convert Bytes to CV2 Image (Numpy)
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return 0 # Handle bad images gracefully

        # 2. Resize
        frame = cv2.resize(frame, (1024, 768))

        # 3. Transform
        img_tensor = self.transform(frame).unsqueeze(0).to(self.device)

        # 4. Inference
        with torch.no_grad():
            density_map = self.model(img_tensor)

        return int(density_map.sum().item())