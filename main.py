from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import base64
import io
import requests
import asyncio

from sam3_service import Sam3Service

OSS_UPLOAD_URL = "https://xiaotu.geiqiutiyu.com/api/common/uploadAi"

gpu_lock = asyncio.Lock() # 全局锁

app = FastAPI(title="SAM3 Image Cutout API")

# 允许所有域名访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

sam3_service: Sam3Service | None = None


@app.on_event("startup")
def load_model():
    global sam3_service
    sam3_service = Sam3Service(device="cuda")


@app.on_event("shutdown")
def unload_model():
    global sam3_service
    if sam3_service:
        sam3_service.clear_cuda()
        sam3_service = None


@app.post("/sam3/cutout")
async def sam3_cutout(
    file: UploadFile = File(...),
    prompt: str = Form("clothes"),
):
    """
    SAM3 抠图接口（返回OSS URL）
    """
    image_bytes = await file.read()
    # image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with Image.open(io.BytesIO(image_bytes)) as img:
        image = img.convert("RGB")
        result = sam3_service.infer(image,prompt)

    # result = sam3_service.infer(image, prompt=prompt)

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    buf.seek(0)
    
    # 上传OSS
    files = {
        "file": ("result.png", buf, "image/png")
    }
    
    try:
        resp = requests.post(OSS_UPLOAD_URL, files=files)
        resp.raise_for_status()
        oss_result = resp.json()
        
        full_url = oss_result["data"]['fullurl']
        
    except Exception as e:
        return {
            "code": 500,
            "message": f"Failed to upload to OSS: {str(e)}",
            "data": {}
        }

    #  # 4. 将二进制图片编码为 Base64 字符串
    # base64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    # # 可选：拼接完整的 Base64 URL 前缀（方便前端直接使用）
    # base64_url = f"data:image/png;base64,{base64_str}"

    # 5. 返回 JSON 格式（包含 Base64 字符串）
    return {
        "code": 200,
        "message": "success",
        "data": {
            "base64_url": full_url     
        }
    }