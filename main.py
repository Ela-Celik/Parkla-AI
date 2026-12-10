from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pydantic import BaseModel, Field
import io
import json
import os
from dotenv import load_dotenv
from PIL import Image
from google import genai
from google.genai import types
from algorithms import calculate_dynamic_spot_confidence, evaluate_user_reputation

load_dotenv()

app = FastAPI(
    title="Parkla AI Service",
    description="Parkla projesi için Araç, Park Tabelası ve Sürücü Ehliyeti Analiz Mikroservisi",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("yolov8n.pt")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ai_client = genai.Client(api_key=GEMINI_API_KEY)
VEHICLE_CLASSES = ["car", "bus", "truck", "motorcycle"]


def analyze_with_gemini(image: Image.Image, prompt: str, json_mode: bool = False) -> str:
    candidate_models = ['gemini-3.5-flash-lite']
    config = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    last_error = "Bilinmeyen hata"

    for model_name in candidate_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=[image, prompt],
                config=config
            )
            reply = response.text.strip()
            print(f"\n--- 🤖 Başarıyla Çalışan Model: {model_name} ---\n")
            return reply
        except Exception as e:
            last_error = str(e)
            print(f"Hata ({model_name}): {last_error}")
            continue

    raise RuntimeError(f"Gemini Hatası: {last_error}")


@app.get("/")
def home():
    return {"message": "Parkla AI Servisi Çalışıyor! (v1.1.0 - Ehliyet OCR Aktif)"}


@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    results = model(image)
    detected_classes = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            detected_classes.append(cls_name)

    has_vehicle = any(cls in VEHICLE_CLASSES for cls in detected_classes)

    has_no_parking_sign = False
    if has_vehicle:
        prompt = (
            "Fotoğrafta araç park etmeyi yasaklayan bir tabela ('Park Yapılmaz', "
            "'Park Etmek Yasaktır', kırmızı dairesel 'P' üzeri kırmızı çizgili tabela vb.) var mı? "
            "Yanıtı SADECE şu JSON formatında ver: {\"has_no_parking_sign\": true veya false}"
        )
        try:
            raw_reply = analyze_with_gemini(image, prompt, json_mode=True)
            parsed = json.loads(raw_reply)
            has_no_parking_sign = bool(parsed.get("has_no_parking_sign", False))
        except Exception as e:
            print(f"Tabela analizi hatası: {e}")

    is_valid = has_vehicle and not has_no_parking_sign
    status = "APPROVED" if is_valid else "REJECTED"

    if not has_vehicle:
        message = "Görselde araç tespit edilemedi."
    elif has_no_parking_sign:
        message = "Park yasağı tabelası tespit edildi, alan park için uygun değil."
    else:
        message = "Geçerli park/araç görseli doğrulandı."

    return {
        "is_valid_parking_image": is_valid,
        "detected_objects": list(set(detected_classes)),
        "has_no_parking_sign": has_no_parking_sign,
        "confidence_score": 0.90 if is_valid else 0.20,
        "status": status,
        "message": message
    }


@app.post("/analyze-license")
async def analyze_license(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    prompt = (
        "Bu görseli incele. Görsel geçerli bir sürücü belgesi (ehliyet) ise üzerindeki bilgileri ayıkla. "
        "Yanıtı SADECE aşağıdaki JSON şemasında ver, okunamayan veya bulunmayan alanlara null yaz:\n"
        "{\n"
        "  \"is_valid_license\": true veya false,\n"
        "  \"full_name\": \"Adı ve Soyadı\",\n"
        "  \"tc_no\": \"11 haneli T.C. Kimlik Numarası\",\n"
        "  \"birth_date\": \"GG.AA.YYYY formatında doğum tarihi\",\n"
        "  \"license_class\": \"Ehliyet sınıfı (ör: B, A2)\",\n"
        "  \"expiry_date\": \"GG.AA.YYYY formatında son geçerlilik tarihi\",\n"
        "  \"document_no\": \"Belge / Seri numarası\"\n"
        "}"
    )

    try:
        raw_reply = analyze_with_gemini(image, prompt, json_mode=True)
        clean_json = raw_reply.replace("```json", "").replace("```", "").strip()
        license_data = json.loads(clean_json)
    except Exception as e:
        return {
            "status": "ERROR",
            "message": f"Ehliyet analizi sırasında hata oluştu: {str(e)}"
        }

    is_valid = bool(license_data.get("is_valid_license", False))
    status = "APPROVED" if is_valid else "REJECTED"
    message = (
        "Sürücü belgesi doğrulandı ve bilgiler başarıyla okundu."
        if is_valid
        else "Görselde geçerli bir sürücü belgesi tespit edilemedi."
    )

    return {
        "status": status,
        "message": message,
        "confidence_score": 0.94 if is_valid else 0.15,
        "extracted_data": license_data
    }


@app.post("/analyze-license-back", tags=["Görüntü Analizi & OCR"])
async def analyze_license_back(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    prompt = (
        "Sen bir sürücü belgesi doğrulama asistanısın. Yüklenen görselin bir T.C. veya uluslararası "
        "sürücü belgesinin ARKA YÜZÜ olup olmadığını kontrol et ve yanıtı SADECE aşağıdaki JSON şemasında ver:\n"
        "{\n"
        "  \"is_valid_license\": true veya false,\n"
        "  \"serial_or_barcode_no\": \"Varsa sağ üst/sol alttaki belge seri veya barkod numarası, yoksa null\",\n"
        "  \"class_details\": [\n"
        "    {\n"
        "      \"license_class\": \"B\",\n"
        "      \"issue_date\": \"GG.AA.YYYY (10. sütun)\",\n"
        "      \"expiry_date\": \"GG.AA.YYYY (11. sütun)\",\n"
        "
