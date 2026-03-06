import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "models/sam3.pt"


class Sam3Service:
    def __init__(self, device="cuda"):
        self.device = device
        self.model = build_sam3_image_model(
            device=device,
            checkpoint_path=str(CKPT_PATH),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        self.processor = Sam3Processor(self.model)

    @torch.inference_mode()
    def infer(self, image: Image.Image, prompt="clothes") -> Image.Image:
        """
        返回：PIL RGBA Image
        """
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(
            state=state,
            prompt=prompt
        )

        masks = output["masks"]
        mask_np = (
            masks.squeeze(0)
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

        image_np = np.array(image)
        h, w = image_np.shape[:2]

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = image_np
        rgba[:, :, 3] = (mask_np > 0).astype(np.uint8) * 255

        return Image.fromarray(rgba, mode="RGBA")

    def clear_cuda(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
