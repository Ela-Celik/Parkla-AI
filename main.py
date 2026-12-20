from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime, timedelta, timezone
import io
import json
import os
import re
from dotenv import load_dotenv
from PIL import Image
from google import genai
from google.genai import types
from algorithms import (
    calculate_dynamic_spot_confidence,
    evaluate_user_reputation,
    format_parking_lot_status,
)

load_dotenv()

app = FastAPI(
    title="Parkla AI Service",
    description="Parkla projesi için Araç, Park Tabelası ve Sürücü Ehliyeti Analiz Mikroservisi",
    version="1.4.0"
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

VERIFICATION_DISCLAIMER = (
    "Not: Bu doğrulama yalnızca görsel OCR, format ve geçerlilik tarihi kontrollerini kapsar; "
    "fiziksel güvenlik unsurları (hologram, çip) ve resmi kurum veri tabanı doğrulaması kesin olarak yapılamaz."
)


def parse_safe_coordinates(latitude: Optional[str], longitude: Optional[str]) -> dict:
    if latitude is None and longitude is None:
        return {
            "latitude": None,
            "longitude": None,
            "is_location_valid": False,
            "location_warning": "Konum verisi gönderilmedi; analiz konumsuz olarak tamamlandı.",
        }
    try:
        lat_val = float(str(latitude).strip().replace(",", "."))
        lng_val = float(str(longitude).strip().replace(",", "."))
        if not (-90.0 <= lat_val <= 90.0 and -180.0 <= lng_val <= 180.0):
            raise ValueError("Koordinat aralığı geçersiz.")
        return {
            "latitude": round(lat_val, 6),
            "longitude": round(lng_val, 6),
            "is_location_valid": True,
            "location_warning": None,
        }
    except (ValueError, TypeError):
        return {
            "latitude": None,
            "longitude": None,
            "is_location_valid": False,
            "location_warning": "Konum verisi hatalı formatta geldi; analiz kesilmeden tamamlandı.",
        }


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
            print(f"\n--- Başarıyla Çalışan Model: {model_name} ---\n")
            return reply
        except Exception as e:
            last_error = str(e)
            print(f"Hata ({model_name}): {last_error}")
            continue

    raise RuntimeError(f"Gemini Hatası: {last_error}")


def analyze_with_gemini_multi(images: list, prompt: str, json_mode: bool = False) -> str:
    candidate_models = ['gemini-3.5-flash-lite']
    config = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    last_error = "Bilinmeyen hata"

    for model_name in candidate_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=[*images, prompt],
                config=config
            )
            return response.text.strip()
        except Exception as e:
            last_error = str(e)
            continue

    raise RuntimeError(f"Gemini Hatası: {last_error}")


def is_date_expired(date_str: Optional[str]) -> Optional[bool]:
    if not date_str:
        return None
    try:
        clean_date = date_str.strip().replace("/", ".").replace("-", ".")
        expiry = datetime.strptime(clean_date, "%d.%m.%Y").date()
        today = datetime.now().date()
        return expiry < today
    except ValueError:
        return None


def is_suspicious_tc(tc_no: Optional[str]) -> bool:
    if not tc_no:
        return True
    digits = re.sub(r"\D", "", str(tc_no))
    if len(digits) != 11 or digits.startswith("0"):
        return True
    if digits in {"12345678901", "11111111110", "10000000146"} or len(set(digits)) == 1:
        return True
    return False


@app.get("/")
def home():
    return {"message": "Parkla AI Servisi Çalışıyor! (v1.4.0 - Harita Doluluk & Güvenli Konum Desteği Aktif)"}


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    expected_status: Optional[str] = Form(None),
    latitude: Optional[str] = Form(None),
    longitude: Optional[str] = Form(None),
):
    location_info = parse_safe_coordinates(latitude, longitude)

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
    has_empty_parking_spot = False

    prompt = (
        "Bu görseli incele ve SADECE aşağıdaki JSON formatında yanıt ver:\n"
        "{\n"
        "  \"is_parking_area\": true veya false,\n"
        "  \"has_no_parking_sign\": true veya false,\n"
        "  \"has_empty_parking_spot\": true veya false\n"
        "}\n"
        "Kurallar:\n"
        "- Görsel açık veya kapalı bir otopark yeri, park çizgileri olan bir alan, yol kenarı park cebi veya araç park edilebilecek bir sokak/alan gösteriyorsa is_parking_area: true yap. Alakasız bir nesne, selfie, hayvan, ev içi veya ekran görüntüsü ise false yap.\n"
        "- Görselde 'Park Yapılmaz', 'Park Etmek Yasaktır' veya kırmızı çizgili 'P' park yasağı tabelası varsa has_no_parking_sign: true yap, yoksa false yap.\n"
        "- has_empty_parking_spot kararını verirken ÇOK DİKKATLİ OL: Sadece tam olarak bir aracın sığabileceği, sınırları çizgilerle veya iki araç arasındaki belirgin boşlukla açıkça görünen gerçek bir park cebi tamamen boşsa true yap. Araç geçiş yolu, boş asfalt zemin, yol kenarındaki rastgele boşluklar, çapraz açıyla çekilmiş kısmi çizgiler veya dolu araç sırasının önündeki boş alanlar KESİNLİKLE boş park yeri sayılmaz. Görseldeki asıl park ceplerinin tamamı veya büyük çoğunluğu araçlarla doluysa, ön planda boş zemin/asfalt görünse bile has_empty_parking_spot: false yap."
    )

    try:
        raw_reply = analyze_with_gemini(image, prompt, json_mode=True)
        clean_json = raw_reply.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean_json)
        is_parking_area = bool(parsed.get("is_parking_area", False))
        has_no_parking_sign = bool(parsed.get("has_no_parking_sign", False))
        has_empty_parking_spot = bool(parsed.get("has_empty_parking_spot", False))
    except Exception as e:
        print(f"Park alanı analizi hatası: {e}")

    is_valid = (is_parking_area or has_vehicle) and not has_no_parking_sign
    is_empty_spot = is_valid and has_empty_parking_spot

    status_mismatch = False
    mismatch_message = ""

    if is_valid and expected_status:
        normalized_choice = expected_status.strip().lower()
        if normalized_choice in ["empty", "bos", "boş", "true"] and not is_empty_spot:
            status_mismatch = True
            mismatch_message = "Boş park yeri seçtiniz ancak görselde boş park alanı tespit edilemedi (alan dolu görünüyor)."
        elif normalized_choice in ["occupied", "full", "dolu", "false"] and is_empty_spot:
            status_mismatch = True
            mismatch_message = "Dolu park yeri seçtiniz ancak görselde boş park alanı bulunuyor."

    final_approved = is_valid and not status_mismatch
    status = "APPROVED" if final_approved else "REJECTED"

    if has_no_parking_sign:
        message = "Park yasağı tabelası tespit edildi, alan park için uygun değil."
    elif not is_valid:
        message = "Görselde geçerli bir park alanı veya araç tespit edilemedi."
    elif status_mismatch:
        message = mismatch_message
    elif is_empty_spot:
        message = "Boş park alanı başarıyla doğrulandı."
    else:
        message = "Dolu park alanı ve araç görseli doğrulandı."

    return {
        "is_valid_parking_image": is_valid,
        "is_empty_spot": is_empty_spot,
        "detected_objects": list(set(detected_classes)),
        "has_no_parking_sign": has_no_parking_sign,
        "confidence_score": 0.92 if final_approved else 0.20,
        "status": status,
        "message": message,
        "location": location_info,
    }


@app.post("/analyze-license", tags=["Görüntü Analizi & OCR"])
async def analyze_license(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    prompt = (
        "Sen sıkı bir sürücü belgesi doğrulama uzmanısın. Yüklenen görselin geçerli bir sürücü belgesinin "
        "SADECE ÖN YÜZÜ olup olmadığını kontrol et ve yanıtı SADECE aşağıdaki JSON şemasında ver:\n"
        "{\n"
        "  \"is_front_side\": true veya false,\n"
        "  \"is_sample_or_fake\": true veya false,\n"
        "  \"fake_reason\": \"Sahte/örnek/ekran görüntüsü/montaj şüphesi varsa kısa açıklama, yoksa null\",\n"
        "  \"full_name\": \"Adı ve Soyadı (okunamıyorsa null)\",\n"
        "  \"tc_no\": \"11 haneli T.C. Kimlik Numarası (okunamıyorsa null)\",\n"
        "  \"birth_date\": \"GG.AA.YYYY formatında doğum tarihi (okunamıyorsa null)\",\n"
        "  \"license_class\": \"Ehliyet sınıfı ör: B, A2 (okunamıyorsa null)\",\n"
        "  \"expiry_date\": \"GG.AA.YYYY formatında 4b son geçerlilik tarihi (okunamıyorsa null)\",\n"
        "  \"document_no\": \"5. maddedeki Belge / Seri numarası (okunamıyorsa null)\"\n"
        "}\n"
        "Kurallar:\n"
        "- Görsel ehliyetin ARKA YÜZÜ ise (tablo/barkod varsa, vesikalık fotoğraf yoksa) is_front_side KESİNLİKLE false olmalı.\n"
        "- Görselde 'ÖRNEK', 'SPECIMEN', 'SAMPLE' ibaresi varsa, fotoğraf yerine çizim/taslak varsa, yazılar dijital olarak sonradan yapıştırılmış gibi duruyorsa veya bir bilgisayar/telefon ekranının fotoğrafı çekilmişse is_sample_or_fake: true yap."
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

    is_front = bool(license_data.get("is_front_side", False))
    is_fake = bool(license_data.get("is_sample_or_fake", False))
    fake_reason = license_data.get("fake_reason")

    required_fields = ["full_name", "tc_no", "birth_date", "license_class", "expiry_date", "document_no"]
    missing_fields = [f for f in required_fields if not license_data.get(f)]

    expired = is_date_expired(license_data.get("expiry_date"))
    bad_tc = is_suspicious_tc(license_data.get("tc_no"))

    reject_reason = None
    if not is_front:
        reject_reason = "Görsel geçerli bir sürücü belgesi ÖN YÜZÜ değil (arka yüz veya alakasız görsel yüklendi)."
    elif is_fake:
        reject_reason = f"Örnek veya sahte belge şüphesi tespit edildi: {fake_reason or 'Geçersiz belge formatı.'}"
    elif missing_fields:
        reject_reason = f"Belge üzerindeki zorunlu alanlar okunamadı veya eksik: {', '.join(missing_fields)}."
    elif bad_tc:
        reject_reason = "T.C. Kimlik Numarası geçersiz veya örnek belge verisi içeriyor."
    elif expired is True:
        reject_reason = f"Sürücü belgesinin geçerlilik süresi dolmuş ({license_data.get('expiry_date')})."
    elif expired is None:
        reject_reason = "Belgenin son geçerlilik tarihi geçerli bir tarih formatında okunamadı."

    is_valid = reject_reason is None
    license_data["is_valid_license"] = is_valid

    return {
        "status": "APPROVED" if is_valid else "REJECTED",
        "message": "Sürücü belgesi ön yüzü doğrulandı ve bilgiler okundu." if is_valid else reject_reason,
        "verification_note": VERIFICATION_DISCLAIMER,
        "confidence_score": 0.90 if is_valid else 0.15,
        "extracted_data": license_data
    }


@app.post("/analyze-license-back", tags=["Görüntü Analizi & OCR"])
async def analyze_license_back(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    prompt = (
        "Sen sıkı bir sürücü belgesi doğrulama asistanısın. Yüklenen görselin bir T.C. veya uluslararası "
        "sürücü belgesinin SADECE ARKA YÜZÜ olup olmadığını kontrol et ve yanıtı SADECE aşağıdaki JSON şemasında ver:\n"
        "{\n"
        "  \"is_back_side\": true veya false,\n"
        "  \"is_sample_or_fake\": true veya false,\n"
        "  \"fake_reason\": \"Sahte/örnek/ekran görüntüsü şüphesi varsa açıklama, yoksa null\",\n"
        "  \"serial_or_barcode_no\": \"Sağ üst veya sol alttaki belge seri/barkod numarası (okunamıyorsa null)\",\n"
        "  \"class_details\": [\n"
        "    {\n"
        "      \"license_class\": \"B\",\n"
        "      \"issue_date\": \"GG.AA.YYYY (10. sütun)\",\n"
        "      \"expiry_date\": \"GG.AA.YYYY (11. sütun)\",\n"
        "      \"restriction_codes\": \"Varsa 12. sütundaki kod, yoksa null\"\n"
        "    }\n"
        "  ],\n"
        "  \"general_restrictions\": \"Varsa 12. madde genel kısıtlama kodları, yoksa null\"\n"
        "}\n"
        "Kurallar:\n"
        "- Görsel ehliyetin ÖN YÜZÜ ise (vesikalık fotoğraf, ad-soyad ön yüzü varsa) is_back_side KESİNLİKLE false olmalı.\n"
        "- 'ÖRNEK', 'SPECIMEN' ibaresi veya dijital manipülasyon/ekran fotoğrafı varsa is_sample_or_fake: true yap."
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

    is_back = bool(back_data.get("is_back_side", False))
    is_fake = bool(back_data.get("is_sample_or_fake", False))
    serial_no = back_data.get("serial_or_barcode_no")
    class_details = back_data.get("class_details") or []

    reject_reason = None
    if not is_back:
        reject_reason = "Görsel geçerli bir sürücü belgesi ARKA YÜZÜ değil (ön yüz veya alakasız görsel yüklendi)."
    elif is_fake:
        reject_reason = f"Örnek veya sahte belge şüphesi tespit edildi: {back_data.get('fake_reason') or 'Geçersiz belge formatı.'}"
    elif not serial_no or not class_details:
        reject_reason = "Arka yüzdeki belge seri/barkod numarası veya ehliyet sınıf tablosu okunamadı."

    is_valid = reject_reason is None
    back_data["is_valid_license"] = is_valid

    return {
        "status": "APPROVED" if is_valid else "REJECTED",
        "message": "Sürücü belgesi arka yüzü doğrulandı ve sınıf bilgileri okundu." if is_valid else reject_reason,
        "verification_note": VERIFICATION_DISCLAIMER,
        "confidence_score": 0.90 if is_valid else 0.15,
        "extracted_data": back_data
    }


@app.post("/verify-license-pair", tags=["Görüntü Analizi & OCR"])
async def verify_license_pair(
    front_file: UploadFile = File(...),
    back_file: UploadFile = File(...)
):
    front_res = await analyze_license(front_file)
    back_res = await analyze_license_back(back_file)

    if front_res.get("status") != "APPROVED":
        return {
            "status": "REJECTED",
            "message": f"Ön yüz doğrulaması başarısız: {front_res.get('message')}",
            "verification_note": VERIFICATION_DISCLAIMER,
            "front_result": front_res,
            "back_result": back_res
        }

    if back_res.get("status") != "APPROVED":
        return {
            "status": "REJECTED",
            "message": f"Arka yüz doğrulaması başarısız: {back_res.get('message')}",
            "verification_note": VERIFICATION_DISCLAIMER,
            "front_result": front_res,
            "back_result": back_res
        }

    front_doc_no = re.sub(r"\W", "", str(front_res["extracted_data"].get("document_no", ""))).upper()
    back_serial_no = re.sub(r"\W", "", str(back_res["extracted_data"].get("serial_or_barcode_no", ""))).upper()

    if not front_doc_no or not back_serial_no or (front_doc_no not in back_serial_no and back_serial_no not in front_doc_no):
        return {
            "status": "REJECTED",
            "message": f"Ön yüz ({front_doc_no}) ve arka yüz ({back_serial_no}) belge/seri numaraları uyuşmuyor. İki görsel farklı ehliyetlere ait.",
            "verification_note": VERIFICATION_DISCLAIMER,
            "front_result": front_res,
            "back_result": back_res
        }

    return {
        "status": "APPROVED",
        "message": "Ehliyetin ön ve arka yüzü doğrulandı, seri numaraları eşleşiyor ve geçerlilik süresi aktif.",
        "verification_note": VERIFICATION_DISCLAIMER,
        "front_data": front_res["extracted_data"],
        "back_data": back_res["extracted_data"]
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
    flagged_fake_reports: int = Field(0, ge=0, example=1)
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


class ParkingLotStatusRequest(BaseModel):
    lot_id: str = Field(..., example="lot_01")
    name: str = Field(..., example="Beşiktaş Kapalı Otopark")
    latitude: float = Field(..., example=41.0422)
    longitude: float = Field(..., example=29.0067)
    available_spots: int = Field(..., ge=0, example=3)
    last_updated_at: str = Field(..., example="2026-12-19T09:20:00Z")


@app.post("/format-parking-lot-status", tags=["Harita & Doluluk"])
def parking_lot_status_endpoint(payload: ParkingLotStatusRequest):
    return format_parking_lot_status(
        lot_id=payload.lot_id,
        name=payload.name,
        latitude=payload.latitude,
        longitude=payload.longitude,
        available_spots=payload.available_spots,
        last_updated_iso=payload.last_updated_at,
    )


@app.get("/map-parking-lots", tags=["Harita & Doluluk"])
def get_sample_map_parking_lots():
    now = datetime.now(timezone.utc)

    sample_lots = [
        format_parking_lot_status(
            lot_id="lot_01",
            name="Merkez Otopark A",
            latitude=41.0082,
            longitude=28.9784,
            available_spots=3,
            last_updated_iso=(now - timedelta(minutes=2)).isoformat(),
        ),
        format_parking_lot_status(
            lot_id="lot_02",
            name="Sahil Otopark B",
            latitude=41.0125,
            longitude=28.9830,
            available_spots=2,
            last_updated_iso=(now - timedelta(minutes=7)).isoformat(),
        ),
        format_parking_lot_status(
            lot_id="lot_03",
            name="Çarşı Otopark C",
            latitude=41.0050,
            longitude=28.9720,
            available_spots=0,
            last_updated_iso=(now - timedelta(minutes=16)).isoformat(),
        ),
    ]

    return {
        "count": len(sample_lots),
        "parking_lots": sample_lots,
    }
