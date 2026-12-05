"""Configuration centrale du projet CENTRIFUGE AI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "saved_models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
METRICS = REPORTS / "metrics"
RAW_FILENAME = "CFG_42_EDS_Data_.xlsx"

SEED = 42
SENSORS = ["Torque", "Vibration", "Temp_Solid", "Temp_Liquid"]
SENSOR_TAGS = {
    "Torque": "30-NI-3271-A",
    "Vibration": "30-VI-3274-A",
    "Temp_Solid": "30-TI-3273",
    "Temp_Liquid": "30-TI-3275",
}
UNITS = {"Torque": "% charge nominale", "Vibration": "mm/s RMS",
         "Temp_Solid": "°C", "Temp_Liquid": "°C"}
LABELS = {"Torque": "Torque", "Vibration": "Vibration",
          "Temp_Solid": "Temp. roulement côté solide", "Temp_Liquid": "Temp. roulement côté liquide"}

# Seuils d'alarme DCS documentés (article Sci. Data 2026) : seuils de référence, pas des preuves de panne.
ALARMS = {"Torque": 85.0, "Vibration": 12.0, "Temp_Solid": 85.0, "Temp_Liquid": 85.0}
# Seuils de surveillance INDICATIFS (à valider avec l'exploitant) : non issus de l'article.
WARNINGS = {"Torque": 80.0, "Vibration": 9.0, "Temp_Solid": 75.0, "Temp_Liquid": 75.0}

RUNNING_TORQUE_MIN = 10.0     # en dessous : arrêt / ralenti
MAX_INTERP_MIN = 10           # lacunes interpolées uniquement si <= 10 min
PHYSICAL_LIMITS = {"Torque": (0, 110), "Vibration": (0, 50), "Temp_Solid": (0, 150), "Temp_Liquid": (0, 150)}

# Zones du Health Index (paramètres indicatifs à valider)
HEALTH_ZONES = [(80, 100, "Bon état", "#22C55E"), (60, 80, "Surveillance", "#F59E0B"),
                (40, 60, "Dégradation", "#F97316"), (0, 40, "État critique", "#EF4444")]
HORIZONS_H = [1, 6, 12, 24]

THEME = {"bg": "#0B1220", "sidebar": "#111C2E", "card": "#172438", "primary": "#3B82F6",
         "teal": "#14B8A6", "success": "#22C55E", "warning": "#F59E0B", "critical": "#EF4444",
         "text": "#F8FAFC", "muted": "#94A3B8"}


def ensure_dirs():
    for p in (DATA_RAW, DATA_PROC, MODELS_DIR, FIGS, METRICS, ROOT / "digital_twin" / "assets"):
        p.mkdir(parents=True, exist_ok=True)
