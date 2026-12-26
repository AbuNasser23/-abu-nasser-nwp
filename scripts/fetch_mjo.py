import json
import os
import urllib.request
from datetime import datetime, timezone

BOM_RMM_URL = "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt"
OUTPUT_PATH = "public/data/mjo_live.json"

PHASE_REGIONS = {
    0: "ضعيفة / داخل الدائرة (غير فعالة)",
    1: "نصف الكرة الغربي وأفريقيا",
    2: "غرب المحيط الهندي وبحر العرب",
    3: "المحيط الهندي وبحر العرب",
    4: "إندونيسيا وشرق المحيط الهندي",
    5: "غرب المحيط الهادئ",
    6: "وسط غرب المحيط الهادئ",
    7: "وسط المحيط الهادئ",
    8: "نصف الكرة الغربي وأفريقيا",
}

def fetch_latest_rmm():
    req = urllib.request.Request(BOM_RMM_URL, headers={"User-Agent": "MarsadAbuNasser/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        lines = resp.read().decode("utf-8", errors="ignore").splitlines()

    for line in reversed(lines):
        parts = line.split()
        if len(parts) >= 7 and parts[0].isdigit():
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            phase = int(float(parts[5]))
            amplitude = float(parts[6])
            if amplitude < 1.0:
                display_phase = 0
            else:
                display_phase = phase
            return {
                "currentPhase": display_phase,
                "amplitude": round(amplitude, 2),
                "updatedAt": f"{year:04d}-{month:02d}-{day:02d}",
                "sourceName": "NOAA / BOM RMM",
                "regionLabel": PHASE_REGIONS.get(display_phase, "غير محدد"),
            }
    raise ValueError("تعذّر العثور على قراءة RMM صالحة في الملف.")

def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    noaa_data = fetch_latest_rmm()

    existing = {}
    if os.path.exists(OUTPUT_PATH):
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    payload = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "noaa": noaa_data,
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

    print(f"تم تحديث {OUTPUT_PATH} بنجاح — الطور: {noaa_data['currentPhase']}، القوة: {noaa_data['amplitude']}")

if __name__ == "__main__":
    main()
