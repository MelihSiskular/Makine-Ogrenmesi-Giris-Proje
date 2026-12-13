"""Park ortamının tüm sabitleri ve varsayılan ayarları.

Klasik yöntem ve RL yöntemleri bu değerleri buradan import eder. Bir değeri değiştirmek
grup kararıdır: değişiklik tüm yöntemlerin sonuçlarını etkiler (bkz. KARSILASTIRMA_NOTLARI.md).
Birimler: metre, saniye, radyan, kilogram.
"""
import math

# --- Araç geometrisi (URDF bu değerlerden üretilir) ---
CAR_LENGTH = 5.0          # gövde uzunluğu
CAR_WIDTH = 2.0           # gövde genişliği
CAR_HEIGHT = 1.0          # gövde yüksekliği (sadece görsel/çarpışma kutusu)
WHEELBASE = 3.0           # aks açıklığı L
TRACK = 1.7               # aynı akstaki iki tekerin merkezleri arası
WHEEL_RADIUS = 0.35
WHEEL_WIDTH = 0.25
CAR_MASS = 1500.0
WHEEL_MASS = 20.0
LR = WHEELBASE / 2        # gövde merkezinden arka aksa uzaklık (merkez iki aksın ortasında)

# --- Sürüş sınırları (aksiyon [-1, 1] -> bu değerler) ---
DELTA_MAX = math.radians(45)   # en fazla ön teker açısı (bisiklet modeli açısı)
A_MAX = 5.0                    # en fazla ivme [m/s²]
V_MAX = 10.0                   # hız sınırı [m/s] (park için fazlasıyla yeterli)
R_MIN = WHEELBASE / math.tan(DELTA_MAX)   # arka aksın en küçük dönüş yarıçapı

# --- Zamanlama ---
SIM_DT = 1 / 240          # PyBullet fizik adımı
POLICY_FREQ = 5           # env.step() sıklığı [Hz]
POLICY_DT = 1 / POLICY_FREQ
SUBSTEPS = round(POLICY_DT / SIM_DT)      # bir env.step() içindeki fizik adımı sayısı (48)

# --- Otopark yerleşimi ---
LOT_WIDTH = 70.0          # duvarlar x = ±35
LOT_HEIGHT = 42.0         # duvarlar y = ±21
WALL_THICKNESS = 1.0
WALL_HEIGHT = 1.5
N_SPOTS = 14              # her sırada park yeri sayısı
SPOT_WIDTH = 4.0
SPOT_LENGTH = 8.0
SPOT_Y_OFFSET = 10.0      # park yerleri y = ±10 .. ±18 arasında

DEFAULT_CONFIG = {
    # Gözlem: her vektör [x, y, vx, vy, cos_h, sin_h], bu ölçeklere bölünmüş
    "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
    "scales": [100.0, 100.0, 5.0, 5.0, 1.0, 1.0],
    # Ödül ve başarı
    "reward_weights": [1.0, 0.3, 0.0, 0.0, 0.02, 0.02],
    "success_goal_reward": 0.12,
    "collision_reward": -5.0,
    # Bölüm
    "duration": 100.0,           # saniye -> 500 adım
    "add_walls": True,
    "vehicles_count": 0,         # boş park yerlerine konacak sabit araç sayısı
    # Fizik
    "lateral_friction": 1.0,     # teker-zemin sürtünmesi
    "drive_force": 3000.0,       # arka teker motorunun en fazla torku [N·m]
    "steer_force": 1e4,          # direksiyon ekleminin en fazla torku
}
