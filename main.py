from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pydantic import BaseModel, Field
from typing import Optional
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
    version="1.2.1"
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
    return {"message": "Parkla AI Servisi Çalışıyor! (v1.2.1 - Boş/Dolu Eşleşme Kontrolü ve Ehliyet OCR Aktif)"}


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    expected_status: Optional[str] = Form(None)  # "empty", "occupied", "bos", "dolu" değerlerini kabul eder
):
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

    is_parking_area = False
    has_no_parking_sign = False

    prompt = (
        "Bu görseli incele ve SADECE aşağıdaki JSON formatında yanıt ver:\n"
        "{\n"
        "  \"is_parking_area\": true veya false,\n"
        "  \"has_no_parking_sign\": true veya false\n"
        "}\n"
        "Kurallar:\n"
        "- Görsel açık veya kapalı bir otopark yeri, park çizgileri olan bir alan, yol kenarı park cebi veya araç park edilebilecek bir sokak/alan gösteriyorsa is_parking_area: true yap. Alakasız bir nesne, selfie, hayvan, ev içi veya ekran görüntüsü ise false yap.\n"
        "- Görselde 'Park Yapılmaz', 'Park Etmek Yasaktır' veya kırmızı çizgili 'P' park yasağı tabelası varsa has_no_parking_sign: true yap, yoksa false yap."
    )

    try:
        raw_reply = analyze_with_gemini(image, prompt, json_mode=True)
        clean_json = raw_reply.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean_json)
        is_parking_area = bool(parsed.get("is_parking_area", False))
        has_no_parking_sign = bool(parsed.get("has_no_parking_sign", False))
    except Exception as e:
        print(f"Park alanı analizi hatası: {e}")

    is_valid = (is_parking_area or has_vehicle) and not has_no_parking_sign
    is_empty_spot = is_valid and not has_vehicle

    # Kullanıcının seçimi (expected_status) ile AI sonucunu (is_empty_spot) karşılaştırma
    status_mismatch = False
    mismatch_message = ""

    if is_valid and expected_status:
        normalized_choice = expected_status.strip().lower()
        if normalized_choice in ["empty", "bos", "boş", "true"] and not is_empty_spot:
            status_mismatch = True
            mismatch_message = "Boş park yeri seçtiniz ancak görselde araç tespit edildi (alan dolu görünüyor)."
        elif normalized_choice in ["occupied", "full", "dolu", "false"] and is_empty_spot:
            status_mismatch = True
            mismatch_message = "Dolu park yeri seçtiniz ancak görseldeki park alanı boş görünüyor."

    final_approved = is_valid and not status_mismatch
    status = "APPROVED" if final_approved else "REJECTED"

    if has_no_parking_sign:
        message = "Park yasağı tabelası tespit edildi, alan park için uygun değil."
    elif not is_valid:
        message = "Görselde geçerli bir park alanı veya araç tespit edilemedi."
    elif status_mismatch:
        message = mismatch_message
    elif has_vehicle:
        message = "Dolu park alanı ve araç görseli doğrulandı."
    else:
        message = "Boş park alanı başarıyla doğrulandı."

    return {
        "is_valid_parking_image": is_valid,
        "is_empty_spot": is_empty_spot,
        "detected_objects": list(set(detected_classes)),
        "has_no_parking_sign": has_no_parking_sign,
        "confidence_score": 0.92 if final_approved else 0.20,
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
        "      \"restriction_codes\": \"Varsa 12. sütundaki kod (örn: 01.06), yoksa null\"\n"
        "    }\n"
        "  ],\n"
        "  \"general_restrictions\": \"Varsa 12. madde genel kısıtlama kodları, yoksa null\"\n"
        "}"
    )

    try:
        raw_reply = analyze_with_gemini(image, prompt, json_mode=True)
        clean_json = raw_reply.replace("```json", "").replace("```", "").strip()
        back_data = json.loads(clean_json)
    except Exception as e:
        return {
            "status": "ERROR",
            "message": f"Ehliyet arka yüz analizi sırasında hata oluştu: {str(e)}"
        }

    is_valid = bool(back_data.get("is_valid_license", False))
    status = "APPROVED" if is_valid else "REJECTED"
    message = (
        "Sürücü belgesi arka yüzü doğrulandı ve sınıf bilgileri okundu."
        if is_valid
        else "Görselde geçerli bir sürücü belgesi arka yüzü tespit edilemedi."
    )

    return {
        "status": status,
        "message": message,
        "confidence_score": 0.94 if is_valid else 0.15,
        "extracted_data": back_data
    }


class SpotConfidenceRequest(BaseModel):
    initial_ai_confidence: float = Field(..., ge=0.0, le=1.0, example=0.92)
    elapsed_minutes: float = Field(..., ge=0.0, example=15.0)
    still_empty_votes: int = Field(0, ge=0, example=2)
    now_occupied_votes: int = Field(0, ge=0, example=0)
    reporter_trust_score: float = Field(1.0, ge=0.0, le=1.0, example=0.90)


@app.post("/calculate-spot-confidence", tags=["Değerlendirme Algoritmaları"])
def spot_confidence_endpoint(payload: SpotConfidenceRequest):
    return calculate_dynamic_spot_confidence(
        initial_ai_confidence=payload.initial_ai_confidence,
        elapsed_minutes=payload.elapsed_minutes,
        still_empty_votes=payload.still_empty_votes,
        now_occupied_votes=payload.now_occupied_votes,
        reporter_trust_score=payload.reporter_trust_score,
    )


class UserReputationRequest(BaseModel):
    user_id: str = Field(..., example="usr_1042")
    total_reports: int = Field(..., ge=0, example=18)
    verified_accurate_reports: int = Field(..., ge=0, example=16)
    flagged_fake_reports: int = Field(..., ge=0, example=1)
    consecutive_fake_streak: int = Field(0, ge=0, example=0)
    is_license_verified: bool = Field(True, example=True)


@app.post("/evaluate-user-reputation", tags=["Değerlendirme Algoritmaları"])
def user_reputation_endpoint(payload: UserReputationRequest):
    return evaluate_user_reputation(
        user_id=payload.user_id,
        total_reports=payload.total_reports,
        verified_accurate_reports=payload.verified_accurate_reports,
        flagged_fake_reports=payload.flagged_fake_reports,
        consecutive_fake_streak=payload.consecutive_fake_streak,
        is_license_verified=payload.is_license_verified,
    )
