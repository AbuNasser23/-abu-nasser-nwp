import json
import os
import urllib.request
from datetime import datetime, timezone

# Live operational Wheeler-Hendon RMM feed (updated daily).
# Note: The legacy path /climate/mjo/graphics/rmm.74toRealtime.txt stopped updating on 2024-02-24.
BOM_RMM_URL = "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"
OUTPUT_PATH = "public/data/mjo_live.json"
HISTORY_DAYS = 40

PHASE_REGIONS = {
    1: "نصف الكرة الغربي وأفريقيا",
    2: "غرب المحيط الهندي",
    3: "شرق المحيط الهندي",
    4: "القارة البحرية (غرب إندونيسيا)",
    5: "القارة البحرية (شرق إندونيسيا)",
    6: "غرب المحيط الهادئ",
    7: "وسط المحيط الهادئ",
    8: "نصف الكرة الغربي وأفريقيا",
}


def fetch_rmm_history(limit_days=HISTORY_DAYS):
    req = urllib.request.Request(
        BOM_RMM_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MarsadAbuNasser/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        lines = resp.read().decode("utf-8", errors="ignore").splitlines()

    points = []
    for line in lines:
        parts = line.split()
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        try:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1 = float(parts[3])
            rmm2 = float(parts[4])
            phase = int(float(parts[5]))
            amplitude = float(parts[6])
        except ValueError:
            continue

        if amplitude >= 99 or abs(rmm1) > 15 or abs(rmm2) > 15 or phase < 1 or phase > 8:
            continue

        points.append({
            "date": f"{year:04d}-{month:02d}-{day:02d}",
            "rmm1": round(rmm1, 3),
            "rmm2": round(rmm2, 3),
            "phase": phase,
            "amplitude": round(amplitude, 3),
        })

    if not points:
        raise ValueError("تعذّر العثور على قراءة صالحة في ملف البيانات.")

    return points[-limit_days:]


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    history = fetch_rmm_history(HISTORY_DAYS)
    latest = history[-1]
    phase = latest["phase"]
    amplitude = round(latest["amplitude"], 2)
    is_weak = amplitude < 1.0
    region = PHASE_REGIONS.get(phase, "غير محدد")
    region_label = f"{region} · ضعيفة داخل الدائرة" if is_weak else region

    existing = {}
    if os.path.exists(OUTPUT_PATH):
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    payload = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "noaa": {
            "currentPhase": phase,
            "amplitude": amplitude,
            "rmm1": latest["rmm1"],
            "rmm2": latest["rmm2"],
            "active": not is_weak,
            "updatedAt": latest["date"],
            "sourceName": "NOAA / BOM",
            "regionLabel": region_label,
            "history": history,
        },
        "ecmwf": existing.get("ecmwf", {
            "currentPhase": None,
            "amplitude": None,
            "updatedAt": "",
            "sourceName": "ECMWF Extended Range",
            "regionLabel": "جاري انتظار التحديث من المصدر",
        }),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"تم تحديث {OUTPUT_PATH} بنجاح — التاريخ: {latest['date']} | "
        f"الطور: {phase} | السعة: {amplitude} | عدد الأيام: {len(history)}"
    )


if __name__ == "__main__":
    main()
