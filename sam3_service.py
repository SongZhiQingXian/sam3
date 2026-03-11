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
        功能：根据文本提示（prompt）在输入图片中分割指定物体（默认是衣物），返回带透明通道的RGBA图片
        参数：
            image: PIL Image对象，输入的原始图片
            prompt: 文本提示词，指定要分割的物体类别，默认值为"clothes"
        返回：PIL RGBA Image对象（透明通道对应分割出的物体区域）
        """
        
        state = self.processor.set_image(image) # 将输入图片传入处理器，初始化处理状态（包含图片的张量表示、特征等）
        output = self.processor.set_text_prompt(    # 为处理器设置文本提示词，结合图片状态进行文本引导的分割推理
            state=state,    # 传入包含图片信息的状态
            prompt=prompt   # 传入指定分割目标的文本提示词
        )

        masks = output["masks"] # 从推理输出中提取分割掩码（mask），掩码是模型预测的物体区域标识
        # mask_np = (
        #     masks.squeeze(0)
        #     .squeeze(0)
        #     .detach()
        #     .cpu()
        #     .numpy()
        # )
        mask_np = masks.detach().cpu().numpy()  # 转换步骤：1. 从计算图分离 2. 移到CPU 3. 转换为numpy数组
        
        # 合并所有实例mask
        mask_np = mask_np[:, 0, :, :] # 维度切片：提取所有实例的第一个通道掩码，形状从 (N, 1, H, W) 变为 (N, H, W) N=实例数量，H=图片高度，W=图片宽度
        mask_np = np.any(mask_np > 0, axis=0).astype(np.uint8) # 合并所有实例掩码：沿实例维度（axis=0）判断是否有像素值>0，合并为单通道掩码
        # astype(np.uint8) 将布尔值转为0/1的整数类型，最终形状为 (H, W)

        image_np = np.array(image) # 将PIL图片转换为numpy数组，方便后续像素级操作
        h, w = image_np.shape[:2] # 获取图片的高度和宽度（忽略通道维度）

        # 创建一个全0的RGBA格式数组，形状为 (H, W, 4)，数据类型为8位无符号整数（0-255）
        # RGBA分别对应：红、绿、蓝、透明通道（Alpha）
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # 将原始图片的RGB通道数据赋值给RGBA数组的前3个通道  
        rgba[:, :, :3] = image_np
        # 设置Alpha通道：掩码区域（mask_np>0）设为255（完全不透明），其余为0（完全透明）   
        rgba[:, :, 3] = (mask_np > 0).astype(np.uint8) * 255    

        return Image.fromarray(rgba, mode="RGBA")

    def clear_cuda(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
