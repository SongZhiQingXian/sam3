from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

from sam3_service import Sam3Service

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
    SAM3 抠图接口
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

    return StreamingResponse(
        buf,
        media_type="image/png"
    )
