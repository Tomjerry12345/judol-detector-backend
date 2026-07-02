"""
FastAPI Backend — Judol Detector API
Endpoint:
  POST /api/check        → cek 1 URL
  POST /api/batch        → cek banyak URL sekaligus
  GET  /api/history      → riwayat hasil

Model .pkl disimpan di Supabase Storage.
Saat startup: coba download dari Supabase → jika tidak ada, train baru lalu upload.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse, quote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import time
import os
import uuid
from datetime import datetime
from supabase import create_client, Client
import tempfile

# ════════════════════════════════════════════════
# SUPABASE CONFIG
# Isi di file .env:
#   SUPABASE_URL=https://xxxx.supabase.co
#   SUPABASE_KEY=your-service-role-key
#   SUPABASE_BUCKET=judol-models
# ════════════════════════════════════════════════

SUPABASE_URL    = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY    = os.environ.get("SUPABASE_KEY", "")
SUPABASE_BUCKET = os.environ.get("SUPABASE_BUCKET", "judol-models")
MODEL_FILENAME  = "judol_model_v2.pkl"
MODEL_TMP_PATH  = os.path.join("/tmp", MODEL_FILENAME)

# ════════════════════════════════════════════════
# SCRAPERAPI CONFIG
# Tambahkan di Vercel Environment Variables:
#   SCRAPER_API_KEY=your_scraperapi_key
# Daftar gratis di: https://scraperapi.com
# ════════════════════════════════════════════════

SCRAPER_API_KEY     = os.environ.get("SCRAPER_API_KEY", "")
BROWSERLESS_API_KEY = os.environ.get("BROWSERLESS_API_KEY", "")

def fetch_via_browserless(url: str) -> str:
    endpoint = f"https://production-sfo.browserless.io/chrome/content?token={BROWSERLESS_API_KEY}"
    payload = {"url": url}
    print(f"[Browserless] Fetching: {url}")
    resp = requests.post(endpoint, json=payload, timeout=30)
    print(f"[Browserless] Status: {resp.status_code}")
    if resp.status_code == 200:
        return resp.text
    raise Exception(f"Browserless status {resp.status_code}: {resp.text[:200]}")

def fetch_url(url: str):
    """
    Fetch URL dengan multiple fallback:
    1. Browserless.io (jika BROWSERLESS_API_KEY diset) — bypass 403/bot detection
    2. ScraperAPI (jika SCRAPER_API_KEY diset)
    3. Requests biasa dengan User-Agent browser
    4. Requests dengan User-Agent mobile
    """
    errors = []

    print(f"[DEBUG] BROWSERLESS_API_KEY={'SET' if BROWSERLESS_API_KEY else 'KOSONG'}")
    print(f"[DEBUG] SCRAPER_API_KEY={'SET' if SCRAPER_API_KEY else 'KOSONG'}")

    # 1. Coba Browserless
    if BROWSERLESS_API_KEY:
        try:
            html = fetch_via_browserless(url)
            # Bungkus jadi objek mirip requests.Response
            class FakeResponse:
                status_code = 200
                text = html
                encoding = "utf-8"
                apparent_encoding = "utf-8"
            return FakeResponse()
        except Exception as e:
            errors.append(f"Browserless error: {e}")

    # 2. Coba ScraperAPI
    if SCRAPER_API_KEY:
        try:
            proxy_url = f"http://api.scraperapi.com?api_key={SCRAPER_API_KEY}&url={quote_plus(url)}"
            r = requests.get(proxy_url, timeout=20)
            if r.status_code == 200:
                return r
            errors.append(f"ScraperAPI status {r.status_code}")
        except Exception as e:
            errors.append(f"ScraperAPI error: {e}")

    # 3. Coba requests biasa
    try:
        session = requests.Session()
        session.headers.update(HEADERS)
        r = session.get(url, timeout=15, allow_redirects=True)
        if r.status_code == 200:
            return r
        errors.append(f"Direct request status {r.status_code}")
    except Exception as e:
        errors.append(f"Direct request error: {e}")

    # 4. Coba User-Agent mobile
    try:
        mobile_headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
            "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        r = requests.get(url, headers=mobile_headers, timeout=15, allow_redirects=True)
        return r
    except Exception as e:
        errors.append(f"Mobile UA error: {e}")
        raise Exception(" | ".join(errors))

def get_supabase():
    if SUPABASE_URL and SUPABASE_KEY:
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    return None

def download_model_from_supabase() -> bool:
    """Download model .pkl dari Supabase Storage ke /tmp/"""
    sb = get_supabase()
    if not sb:
        print("[Supabase] ENV tidak dikonfigurasi, skip download.")
        return False
    try:
        print(f"[Supabase] Mencoba download {MODEL_FILENAME}...")
        data = sb.storage.from_(SUPABASE_BUCKET).download(MODEL_FILENAME)
        with open(MODEL_TMP_PATH, "wb") as f:
            f.write(data)
        print(f"[Supabase] Model berhasil didownload → {MODEL_TMP_PATH}")
        return True
    except Exception as e:
        print(f"[Supabase] Model belum ada / gagal download: {e}")
        return False

def upload_model_to_supabase() -> bool:
    """Upload model .pkl dari /tmp/ ke Supabase Storage"""
    sb = get_supabase()
    if not sb:
        return False
    try:
        with open(MODEL_TMP_PATH, "rb") as f:
            data = f.read()
        sb.storage.from_(SUPABASE_BUCKET).upload(
            MODEL_FILENAME, data,
            file_options={"content-type": "application/octet-stream", "upsert": "true"}
        )
        print(f"[Supabase] Model berhasil diupload ke bucket '{SUPABASE_BUCKET}'")
        return True
    except Exception as e:
        print(f"[Supabase] Gagal upload model: {e}")
        return False

# ════════════════════════════════════════════════
# APP
# ════════════════════════════════════════════════

app = FastAPI(title="Judol Detector API", version="1.0.0")

ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory history ──
history_store: List[dict] = []

# ════════════════════════════════════════════════
# DETECTION CONFIG
# ════════════════════════════════════════════════

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    "Connection": "keep-alive",
    "Referer": "https://www.google.com/",
}

SAFE_DOMAINS = [
    "wikipedia.org","wikimedia.org","google.com","youtube.com","facebook.com",
    "instagram.com","twitter.com","x.com","linkedin.com","kompas.com",
    "detik.com","tribunnews.com","cnnindonesia.com","liputan6.com","tempo.co",
    "republika.co.id","okezone.com","github.com","stackoverflow.com","medium.com",
    "shopee.co.id","tokopedia.com","lazada.co.id","bukalapak.com",
    "gojek.com","grab.com","traveloka.com","tiket.com",
    "bca.co.id","bni.co.id","bri.co.id","mandiri.co.id",
    "kominfo.go.id","ppatk.go.id","polri.go.id","anthropic.com","openai.com",
    "https://judol-detector-frontend.vercel.app/"
]

JUDOL_DOMAIN_KEYWORDS = [
    "slot","judi","togel","casino","poker","bet","gacor",
    "jackpot","sbobet","spin","taruhan","agen88","maxwin","scatter","mahjong",
]

JUDOL_KEYWORDS_WEIGHTED = {
    "high": [
        "deposit","withdraw","wd","daftar sekarang","link alternatif","anti blokir",
        "bocoran rtp","pola gacor","trik menang slot","prediksi togel","new member",
        "bonus deposit","cashback","winrate","anti rungkad","scatter hitam",
        "maxwin hari ini","situs slot gacor","agen togel","bandar judi",
        "chips gratis","free spin tanpa deposit","jackpot progresif",
    ],
    "medium": [
        "slot online","judi online","casino online","togel online","poker online",
        "sbobet","taruhan bola","mix parlay","pragmatic play","pg soft","habanero",
        "slot88","gates of olympus","sweet bonanza","starlight princess",
        "mahjong ways","live casino","baccarat","roulette",
    ],
    "low": [
        "slot","judi","togel","casino","poker","betting","jackpot","spin","taruhan","gambling","bet",
    ]
}

INFORMATIONAL_CONTEXT = [
    "wikipedia","ensiklopedia","menurut","berdasarkan","penelitian","sejarah",
    "definisi","pengertian","adalah","merupakan","dilarang","ilegal","hukum",
    "undang-undang","pasal","bahaya","dampak negatif","kecanduan","kerugian",
    "berita","laporan","artikel","dikutip","sumber","pemerintah","kominfo",
    "blokir","ditangkap","dihukum",
]

TRANSACTION_ELEMENTS = [
    "daftar","register","login","masuk","deposit","withdraw","wd","top up",
    "transfer","bayar","beli chip","claim bonus","ambil bonus","daftar vip",
]

TRAINING_DATA = {
    "judol_promo": [
        "daftar slot online gacor hari ini bonus new member 100",
        "situs judi slot terpercaya deposit 10rb withdraw cepat",
        "slot pragmatic play maxwin jackpot hari ini pola gacor",
        "casino online uang asli indonesia live dealer terpercaya",
        "bandar togel online resmi prediksi jitu 4d 3d 2d",
        "agen judi bola sbobet mix parlay terpercaya",
        "poker online deposit pulsa tanpa potongan idn play",
        "rtp slot tertinggi bocoran gacor anti rungkad",
        "promo bonus cashback mingguan rollingan member setia",
        "link alternatif tidak diblokir daftar sekarang gratis",
        "scatter hitam mahjong ways maxwin hari ini gacor",
        "gates olympus slot gacor pola terbaru 2024",
        "sweet bonanza anti lag maxwin jackpot besar",
        "judi online terpercaya deposit dana ovo gopay",
        "free spin tanpa deposit new member chips gratis",
        "winrate tertinggi slot online trik ampuh menang",
        "online gambling slot machine win real money deposit now",
        "play slot gacor maxwin jackpot bonus claim register",
    ],
    "judol_info": [
        "judi online adalah kegiatan perjudian yang dilakukan melalui internet",
        "sejarah perjudian daring dimulai pada tahun 1994 di internet",
        "dampak negatif judi online terhadap kesehatan mental dan keuangan",
        "pemerintah indonesia melarang dan memblokir situs judi online",
        "kominfo telah memblokir ribuan situs judol ilegal di indonesia",
        "bahaya kecanduan judi online bagi remaja dan keluarga",
        "hukum dan undang-undang perjudian di indonesia pasal ite",
        "penelitian menunjukkan dampak buruk perjudian online",
        "berita penangkapan bandar judi online oleh polisi bareskrim",
        "artikel wikipedia tentang sejarah dan regulasi judi daring",
        "gambling addiction is a serious mental health condition",
        "history of online gambling regulation around the world",
    ],
    "bukan_judol": [
        "menu makanan restoran taco burrito harga promo",
        "berita teknologi terbaru smartphone iphone android",
        "tutorial belajar coding python javascript untuk pemula",
        "promo diskon belanja shopee tokopedia harbolnas",
        "lowongan kerja terbaru 2024 gaji umr jakarta",
        "resep masakan indonesia nasi goreng ayam bakar",
        "tips kesehatan olahraga diet sehat untuk tubuh ideal",
        "destinasi wisata indonesia bali lombok raja ampat",
        "investasi saham reksa dana untuk pemula",
        "kursus online gratis sertifikat google coursera",
        "film bioskop terbaru 2024 jadwal tayang",
        "restaurant food menu price delivery service",
        "travel destination hotel booking vacation",
        "technology news update software hardware",
        "health tips fitness exercise nutrition",
        "sistem deteksi situs judi online cek url sekarang",
        "judol score ml promo pct informasi login form",
        "hasil analisis url verdict aman mencurigakan",
        "detektor judol permikomnas cek batch riwayat",
        "url terdeteksi judol score 53 persen analisis domain",
    ]
}

# ════════════════════════════════════════════════
# ML MODEL — load dari Supabase atau train ulang
# ════════════════════════════════════════════════

_model = None

def train_model():
    """Train model baru dari training data"""
    print("[ML] Melatih model baru...")
    texts, labels = [], []
    for label, samples in TRAINING_DATA.items():
        for text in samples:
            texts.append(text.lower())
            labels.append(label)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,3), max_features=8000, sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs"))
    ])
    model.fit(texts, labels)
    print(f"[ML] Model dilatih dengan {len(texts)} sampel")
    return model

def get_model():
    """Load model: prioritas Supabase → /tmp/ lokal → train baru"""
    global _model
    if _model is not None:
        return _model

    # 1. Coba download dari Supabase
    downloaded = download_model_from_supabase()

    # 2. Coba load dari /tmp/ (hasil download atau cache)
    if downloaded and os.path.exists(MODEL_TMP_PATH):
        try:
            _model = joblib.load(MODEL_TMP_PATH)
            print(f"[ML] Model dimuat dari {MODEL_TMP_PATH}")
            return _model
        except Exception as e:
            print(f"[ML] Gagal load model dari file: {e}")

    # 3. Train model baru
    _model = train_model()
    joblib.dump(_model, MODEL_TMP_PATH)

    # 4. Upload ke Supabase supaya tidak perlu train ulang
    upload_model_to_supabase()

    return _model

# Preload model saat startup
@app.on_event("startup")
async def startup_event():
    print("[Startup] Memuat model ML...")
    get_model()
    print("[Startup] Selesai, API siap digunakan.")

# ════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ════════════════════════════════════════════════

def analyze_domain(url):
    domain = urlparse(url).netloc.lower().replace("www.", "")
    for safe in SAFE_DOMAINS:
        if safe in domain:
            return "safe", domain, -0.8
    for bad in JUDOL_DOMAIN_KEYWORDS:
        if bad in domain:
            return "judol", domain, 0.9
    return "neutral", domain, 0.0

def analyze_keywords(full_text):
    text_lower = full_text.lower()
    matched = {"high": [], "medium": [], "low": []}
    for level, keywords in JUDOL_KEYWORDS_WEIGHTED.items():
        for kw in keywords:
            if kw.lower() in text_lower:
                matched[level].append(kw)
    score = min(len(matched["high"])*0.4 + len(matched["medium"])*0.2 + len(matched["low"])*0.05, 1.0)
    return score, matched

def analyze_context(full_text, soup):
    text_lower = full_text.lower()
    info_hits = sum(1 for w in INFORMATIONAL_CONTEXT if w in text_lower)
    info_score = min(info_hits / 5.0, 1.0)
    transaction_hits = []
    for el in soup.find_all(["button","a","input"]):
        combined = f"{el.get_text(strip=True).lower()} {el.get('value','').lower()} {el.get('href','').lower()}"
        for kw in TRANSACTION_ELEMENTS:
            if kw in combined and kw not in transaction_hits:
                transaction_hits.append(kw)
    forms = soup.find_all("form")
    has_login_form = any(any(w in str(f).lower() for w in ["login","daftar","register","deposit"]) for f in forms)
    trans_score = min(len(transaction_hits)*0.2 + (0.3 if has_login_form else 0), 1.0)
    return info_score, trans_score, transaction_hits, has_login_form

def detect_url(url: str) -> dict:
    model = get_model()
    try:
        r = fetch_url(url)
        r.encoding = r.apparent_encoding
        html = r.text if r.status_code == 200 else None
    except Exception as e:
        return {"url": url, "error": str(e), "level": "error", "verdict": "GAGAL", "score": 0,
                "id": str(uuid.uuid4())[:8], "checked_at": datetime.now().isoformat(),
                "domain": "", "ml_promo_pct": 0, "kw_high": [], "kw_medium": [], "kw_low": [],
                "trans_elements": [], "has_login_form": False, "informational_pct": 0}

    if not html:
        return {"url": url, "error": f"Status non-200 ({r.status_code})", "level": "error", "verdict": "GAGAL", "score": 0,
                "id": str(uuid.uuid4())[:8], "checked_at": datetime.now().isoformat(),
                "domain": "", "ml_promo_pct": 0, "kw_high": [], "kw_medium": [], "kw_low": [],
                "trans_elements": [], "has_login_form": False, "informational_pct": 0}

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script","style","meta","link","noscript"]):
        tag.decompose()

    full_text = soup.get_text(separator=" ", strip=True)
    texts = [t.strip() for t in soup.find_all(string=True) if t.strip() and len(t.strip()) > 3]

    domain_status, domain_name, domain_modifier = analyze_domain(url)
    kw_score, kw_matched = analyze_keywords(full_text)
    info_score, trans_score, trans_hits, has_login_form = analyze_context(full_text, soup)

    ml_judol_promo = ml_judol_info = ml_bukan = 0
    for text in texts[:150]:
        try:
            proba = model.predict_proba([text.lower()])[0]
            predicted = model.classes_[proba.argmax()]
            if predicted == "judol_promo": ml_judol_promo += 1
            elif predicted == "judol_info": ml_judol_info += 1
            else: ml_bukan += 1
        except: pass

    total_ml = max(ml_judol_promo + ml_judol_info + ml_bukan, 1)
    ml_promo_ratio = ml_judol_promo / total_ml

    base_score = (ml_promo_ratio*0.5) + (kw_score*0.3) + (trans_score*0.2)
    context_penalty = info_score * 0.3 * (1 - ml_promo_ratio)
    final_score = max(0.0, min(1.0, base_score - context_penalty + domain_modifier*abs(domain_modifier)*0.5))

    if domain_status == "safe" and ml_promo_ratio < 0.1:
        level, verdict = "aman", "AMAN"
    elif domain_status == "judol":
        level, verdict = "judol", "JUDOL"
    elif final_score >= 0.5:
        level, verdict = "judol", "JUDOL"
    elif final_score >= 0.25:
        level, verdict = "mencurigakan", "MENCURIGAKAN"
    else:
        level, verdict = "aman", "AMAN"

    return {
        "id": str(uuid.uuid4())[:8],
        "url": url,
        "domain": domain_name,
        "verdict": verdict,
        "level": level,
        "score": round(final_score * 100, 1),
        "ml_promo_pct": round(ml_promo_ratio * 100, 1),
        "kw_high": kw_matched["high"][:5],
        "kw_medium": kw_matched["medium"][:5],
        "kw_low": kw_matched["low"][:5],
        "trans_elements": trans_hits[:5],
        "has_login_form": has_login_form,
        "informational_pct": round(info_score * 100, 1),
        "checked_at": datetime.now().isoformat(),
        "error": None
    }

# ════════════════════════════════════════════════
# SCHEMAS
# ════════════════════════════════════════════════

class CheckRequest(BaseModel):
    url: str

class BatchRequest(BaseModel):
    urls: List[str]

# ════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════

@app.get("/")
def root():
    return {"message": "Judol Detector API v1.0", "status": "running"}

@app.post("/api/check")
def check_url(req: CheckRequest):
    url = req.url.strip()
    if not url.startswith("http"):
        url = "https://" + url
    result = detect_url(url)
    history_store.insert(0, result)
    if len(history_store) > 100:
        history_store.pop()
    return result

@app.post("/api/batch")
def check_batch(req: BatchRequest):
    results = []
    for url in req.urls[:50]:
        url = url.strip()
        if not url or url.startswith("#"):
            continue
        if not url.startswith("http"):
            url = "https://" + url
        result = detect_url(url)
        history_store.insert(0, result)
        results.append(result)
        time.sleep(0.5)

    summary = {
        "total": len(results),
        "judol": sum(1 for r in results if r["level"] == "judol"),
        "mencurigakan": sum(1 for r in results if r["level"] == "mencurigakan"),
        "aman": sum(1 for r in results if r["level"] == "aman"),
        "error": sum(1 for r in results if r["level"] == "error"),
    }
    return {"summary": summary, "results": results}

@app.get("/api/history")
def get_history(limit: int = 50):
    return {"history": history_store[:limit], "total": len(history_store)}

@app.delete("/api/history")
def clear_history():
    history_store.clear()
    return {"message": "History cleared"}