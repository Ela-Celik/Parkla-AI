import math
from datetime import datetime, timezone


def calculate_dynamic_spot_confidence(
    initial_ai_confidence: float,
    elapsed_minutes: float,
    still_empty_votes: int = 0,
    now_occupied_votes: int = 0,
    reporter_trust_score: float = 1.0,
    half_life_minutes: float = 10.0,
) -> dict:
    safe_elapsed = max(0.0, elapsed_minutes)

    if safe_elapsed >= 15.0:
        return {
            "spot_status": "EXPIRED",
            "is_expired": True,
            "is_fresh": False,
            "should_remove_from_map": True,
            "dynamic_confidence_score": 0.0,
            "initial_confidence": round(initial_ai_confidence, 4),
            "time_decay_factor": 0.0,
            "elapsed_minutes": safe_elapsed,
            "net_vote_impact": 0.0,
            "updated_text": "15+ dk önce güncellendi",
            "recommendation": "Bu park bildirimi zaman aşımına uğradı ve sistemden kaldırılmalıdır.",
            "notification_message": "Bu park bildirimi zaman aşımına uğradı.",
        }

    trust_multiplier = 0.7 + (0.3 * max(0.0, min(1.0, reporter_trust_score)))
    base_confidence = max(0.0, min(1.0, initial_ai_confidence)) * trust_multiplier

    decay_constant = math.log(2) / max(1.0, half_life_minutes)
    time_decay_factor = math.exp(-decay_constant * safe_elapsed)
    decayed_confidence = base_confidence * time_decay_factor

    vote_adjustment = (still_empty_votes * 0.08) - (now_occupied_votes * 0.35)
    final_score = round(max(0.0, min(1.0, decayed_confidence + vote_adjustment)), 4)

    if safe_elapsed <= 3.0:
        spot_status = "HIGH_CONFIDENCE"
        updated_text = "1-3 dk önce güncellendi"
        recommendation = "Park yeri yüksek olasılıkla hâlâ boş (Yeşil Pin - 1-3 dk)."
    elif safe_elapsed < 10.0:
        spot_status = "MODERATE_CONFIDENCE"
        updated_text = "5-10 dk önce güncellendi"
        recommendation = "Park yeri orta güvenilirlikte, dolmuş olabilir (Sarı Pin - 5-10 dk)."
    else:
        spot_status = "LOW_CONFIDENCE"
        updated_text = "10-15 dk önce güncellendi"
        recommendation = "Park yeri düşük güvenilirlikte, süresi dolmak üzere (Turuncu/Kırmızı Pin - 10-15 dk)."

    if now_occupied_votes >= 2 and final_score < 0.30:
        spot_status = "EXPIRED_OR_OCCUPIED"
        recommendation = "Kullanıcı bildirimlerine göre park yeri doldu (Pasif Pin)."

    return {
        "spot_status": spot_status,
        "is_expired": False,
        "is_fresh": True,
        "should_remove_from_map": False,
        "dynamic_confidence_score": final_score,
        "initial_confidence": round(initial_ai_confidence, 4),
        "time_decay_factor": round(time_decay_factor, 4),
        "elapsed_minutes": safe_elapsed,
        "net_vote_impact": round(vote_adjustment, 4),
        "updated_text": updated_text,
        "recommendation": recommendation,
        "notification_message": None,
    }


def format_parking_lot_status(
    lot_id: str,
    name: str,
    latitude: float,
    longitude: float,
    available_spots: int,
    last_updated_iso: str,
) -> dict:
    now = datetime.now(timezone.utc)
    updated_dt = datetime.fromisoformat(last_updated_iso.replace("Z", "+00:00"))
    if updated_dt.tzinfo is None:
        updated_dt = updated_dt.replace(tzinfo=timezone.utc)

    elapsed_minutes = max(0.0, (now - updated_dt).total_seconds() / 60.0)
    safe_spots = max(0, available_spots)

    if elapsed_minutes >= 15.0:
        is_expired = True
        is_fresh = False
        spot_confidence = "EXPIRED"
        updated_text = "15 dk önce güncellendi"
        status = "EXPIRED"
        display_label = f"Güncel değil – {updated_text}"
        notification_message = "Bu otopark verisi zaman aşımına uğradı."
    else:
        is_expired = False
        is_fresh = True
        notification_message = None

        if elapsed_minutes <= 3.0:
            spot_confidence = "HIGH_CONFIDENCE"
            updated_text = "1-3 dk önce güncellendi"
        elif elapsed_minutes < 10.0:
            spot_confidence = "MODERATE_CONFIDENCE"
            updated_text = "5-10 dk önce güncellendi"
        else:
            spot_confidence = "LOW_CONFIDENCE"
            updated_text = "10-15 dk önce güncellendi"

        if safe_spots > 0:
            status = "AVAILABLE"
            display_label = f"{safe_spots} Boş Yer – {updated_text}"
        else:
            status = "FULL"
            display_label = f"Dolu – {updated_text}"

    return {
        "lot_id": lot_id,
        "name": name,
        "available_spots": safe_spots,
        "status": status,
        "spot_confidence": spot_confidence,
        "last_updated_at": updated_dt.isoformat(),
        "elapsed_minutes": round(elapsed_minutes, 1),
        "updated_text": updated_text,
        "display_label": display_label,
        "latitude": latitude,
        "longitude": longitude,
        "is_fresh": is_fresh,
        "is_expired": is_expired,
        "notification_message": notification_message,
    }


def evaluate_user_reputation(
    user_id: str,
    total_reports: int,
    verified_accurate_reports: int,
    flagged_fake_reports: int,
    consecutive_fake_streak: int = 0,
    is_license_verified: bool = True,
) -> dict:
    safe_total = max(0, total_reports)
    safe_accurate = max(0, min(safe_total, verified_accurate_reports))
    safe_fake = max(0, min(safe_total, flagged_fake_reports))

    smoothed_accuracy = (safe_accurate + 2.0) / (safe_total + 4.0)
    fake_penalty = (safe_fake * 0.12) + (max(0, consecutive_fake_streak) * 0.15)
    verification_bonus = 0.10 if is_license_verified else 0.0

    trust_score = round(
        max(0.0, min(1.0, smoothed_accuracy - fake_penalty + verification_bonus)), 4
    )

    leaderboard_points = max(
        0,
        (safe_accurate * 25) - (safe_fake * 40) + (50 if is_license_verified else 0),
    )

    if trust_score < 0.35 or consecutive_fake_streak >= 3:
        account_status = "RESTRICTED_SPAM_FILTER"
        allow_instant_publish = False
        badge = "Kısıtlı Hesap (Doğrulama Gerekli)"
        filter_reason = "Yüksek sahte bildirim oranı nedeniyle bildirimler haritada yayınlanmadan önce 2 kullanıcı onayı bekleyecek."
    elif leaderboard_points >= 500 and trust_score >= 0.85:
        account_status = "ACTIVE_TRUSTED"
        allow_instant_publish = True
        badge = "Usta Park Kılavuzu"
        filter_reason = "Yüksek itibar skoru: Bildirimler haritada anında yayınlanır ve 1.3x güven ağırlığı alır."
    elif leaderboard_points >= 150 and trust_score >= 0.65:
        account_status = "ACTIVE_VERIFIED"
        allow_instant_publish = True
        badge = "Güvenilir Gözcü"
        filter_reason = "Doğrulanmış sürücü: Bildirimler haritada anında yayınlanır."
    else:
        account_status = "ACTIVE_STANDARD"
        allow_instant_publish = True
        badge = "Yeni Sürücü"
        filter_reason = "Standart yayın yetkisi aktif."

    return {
        "user_id": user_id,
        "account_status": account_status,
        "trust_score": trust_score,
        "allow_instant_publish": allow_instant_publish,
        "leaderboard_points": leaderboard_points,
        "badge": badge,
        "is_license_verified": is_license_verified,
        "filter_decision": filter_reason,
    }
