import math


def calculate_dynamic_spot_confidence(
    initial_ai_confidence: float,
    elapsed_minutes: float,
    still_empty_votes: int = 0,
    now_occupied_votes: int = 0,
    reporter_trust_score: float = 1.0,
    half_life_minutes: float = 20.0,
) -> dict:
    """
    Park noktaları için Üstel Zaman Erimesi (Exponential Time Decay) ve
    kitle kaynaklı ('hâlâ boş/dolu') oylama tabanlı dinamik güven skoru hesaplar.
    """
    # 1. Bildirimi yapan kullanıcının itibar katsayısı ile başlangıç skorunu ağırlıklandır
    trust_multiplier = 0.7 + (0.3 * max(0.0, min(1.0, reporter_trust_score)))
    base_confidence = max(0.0, min(1.0, initial_ai_confidence)) * trust_multiplier

    # 2. Üstel Zaman Erimesi: C(t) = C0 * e^(-lambda * t), lambda = ln(2) / T_1/2
    decay_constant = math.log(2) / max(1.0, half_life_minutes)
    time_decay_factor = math.exp(-decay_constant * max(0.0, elapsed_minutes))
    decayed_confidence = base_confidence * time_decay_factor

    # 3. Mobil uygulamadan gelen "hâlâ boş" (+0.08) ve "dolu" (-0.35) oylarının etkisi
    vote_adjustment = (still_empty_votes * 0.08) - (now_occupied_votes * 0.35)
    final_score = round(max(0.0, min(1.0, decayed_confidence + vote_adjustment)), 4)

    # 4. Harita pin durumu sınıflandırması
    if final_score >= 0.70:
        spot_status = "HIGH_CONFIDENCE"
        recommendation = "Park yeri yüksek olasılıkla hâlâ boş (Yeşil Pin)."
    elif final_score >= 0.40:
        spot_status = "MODERATE_CONFIDENCE"
        recommendation = "Park yeri dolmuş olabilir, kullanıcı teyidi önerilir (Sarı Pin)."
    else:
        spot_status = "EXPIRED_OR_OCCUPIED"
        recommendation = "Bildirim süresi doldu veya park yeri doldu (Kırmızı/Pasif Pin)."

    return {
        "spot_status": spot_status,
        "dynamic_confidence_score": final_score,
        "initial_confidence": round(initial_ai_confidence, 4),
        "time_decay_factor": round(time_decay_factor, 4),
        "elapsed_minutes": elapsed_minutes,
        "net_vote_impact": round(vote_adjustment, 4),
        "recommendation": recommendation,
    }
def evaluate_user_reputation(
    user_id: str,
    total_reports: int,
    verified_accurate_reports: int,
    flagged_fake_reports: int,
    consecutive_fake_streak: int = 0,
    is_license_verified: bool = True,
) -> dict:
    """
    Kullanıcının geçmiş bildirim doğruluğu, sahte bildirim cezaları ve ehliyet
    onay durumuna göre İtibar Skoru (Trust Score), Rozet ve Spam Filtresi hesaplar.
    """
    safe_total = max(0, total_reports)
    safe_accurate = max(0, min(safe_total, verified_accurate_reports))
    safe_fake = max(0, min(safe_total, flagged_fake_reports))

    # 1. Laplace düzeltmeli temel doğruluk oranı (yeni kullanıcılar 0.50 ile dengeli başlar)
    smoothed_accuracy = (safe_accurate + 2.0) / (safe_total + 4.0)

    # 2. Sahte bildirim ve art arda spam cezaları
    fake_penalty = (safe_fake * 0.12) + (max(0, consecutive_fake_streak) * 0.15)

    # 3. Ehliyet doğrulaması yapılmış sürücü bonusu (+0.10)
    verification_bonus = 0.10 if is_license_verified else 0.0

    # 4. Nihai İtibar Skoru (0.00 - 1.00 arası)
    trust_score = round(
        max(0.0, min(1.0, smoothed_accuracy - fake_penalty + verification_bonus)), 4
    )

    # 5. Liderlik tablosu puanı ve rozet belirleme
    leaderboard_points = max(
        0,
        (safe_accurate * 25) - (safe_fake * 40) + (50 if is_license_verified else 0),
    )

    # 6. Sahte bildirim koruma kalkanı (Spam / Troll Filtresi)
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