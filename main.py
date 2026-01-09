# main.py (Python Backend Kök Dizini)

import os
import uuid
import uvicorn
import whisper
import tempfile
import json
import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# GEMINI İMPORTLARI
from google import genai
from google.genai import types 
from google.genai.errors import APIError 

# --- Sabitler ---
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}

# Pydantic Modeli: Yazılı metin girişi için veri yapısı
class TextRequest(BaseModel):
    text: str

# .env dosyasını yükle (GEMINI_API_KEY, PORT ve HOST için)
load_dotenv()

# FastAPI uygulamasını başlat
app = FastAPI()

# CORS Middleware Yapılandırması
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Prodüksiyonda spesifik origin'ler belirtin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global Değişkenler ---
model = None
client = None

# WHISPER MODELİNİ YÜKLEME (1. HAFTA)
try:
    print("Whisper model yükleniyor (small)...")
    model = whisper.load_model("small") 
    print("Whisper model başarıyla yüklendi.")
except Exception as e:
    print(f"Whisper yüklenirken hata: {e}. Model transkripsiyon için kullanılamayacak.")

# GEMINI İSTEMCİSİNİ BAŞLATMA (2. HAFTA)
if os.getenv("GEMINI_API_KEY"):
    try:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        print("Gemini istemcisi başarıyla başlatıldı.")
    except Exception as e:
        print(f"Gemini istemcisini başlatma hatası: {e}")
else:
    print("UYARI: GEMINI_API_KEY .env dosyasında bulunamadı. LLM analizleri çalışmayacaktır.")


@app.get("/")
def read_root():
    """API'nin durumunu kontrol etmek için basit bir uç nokta."""
    return {
        "message": "Innermap Backend Çalışıyor", 
        "whisper_status": "Ready" if model else "Error (Check Logs)",
        "gemini_status": "Ready" if client else "Error (API Key Missing)"
    }

# --- 1. HAFTA HEDEFİ: Ses Transkripsiyonu ---
@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Flutter'dan gelen ses dosyasını alır, Whisper ile metne çevirir ve döndürür.
    """
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Whisper model servisi hazır değil."
        )

    # Dosya türü doğrulaması
    file_ext = os.path.splitext(file.filename or "")[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Desteklenmeyen dosya formatı: {file_ext}. Desteklenen formatlar: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Güvenli dosya adı oluştur (Path Traversal koruması)
    safe_filename = f"{uuid.uuid4()}{file_ext}"
    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, safe_filename)
    
    try:
        content = await file.read()
        
        # Dosya boyutu kontrolü
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413, 
                detail=f"Dosya boyutu çok büyük. Maksimum boyut: {MAX_FILE_SIZE // (1024 * 1024)}MB"
            )
        
        with open(temp_file_path, "wb") as f:
            f.write(content)

        print(f"[LOG] Dosya kaydedildi: {temp_file_path}")

        # Whisper transkripsiyonu (asyncio.to_thread ile modern yaklaşım)
        result = await asyncio.to_thread(model.transcribe, temp_file_path)
        transcript = result["text"]
        
        # Log mesajı iyileştirmesi
        preview = transcript[:50] + "..." if len(transcript) > 50 else transcript
        print(f"[LOG] Transkripsiyon tamamlandı: {preview}")

        return JSONResponse(content={
            "success": True,
            "transcript": transcript,
            "language": result.get("language", "unknown")
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Transkripsiyon hatası: {e}")
        raise HTTPException(status_code=500, detail=f"Sunucu hatası: {e}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

# --- 2. HAFTA HEDEFİ: Metin Analizi ve JSON Çıktısı ---
@app.post("/analyze_text")
async def analyze_text(request: TextRequest):
    """
    Flutter'dan gelen metni alır ve Gemini LLM kullanarak yapılandırılmış JSON (Node/Edge) döndürür.
    """
    if client is None:
        raise HTTPException(
            status_code=503, 
            detail="Gemini API istemcisi hazır değil. Lütfen API anahtarını kontrol edin."
        )

    # Prompt Mühendisliği: JSON şemasını talep et
    prompt_text = f"""
    Sen, karmaşık metinleri zihin haritasına dönüştüren bir yapay zeka sistemisin. 
    Aşağıdaki metni analiz et ve ana kavramları (Nodes) ve bu kavramlar arasındaki ilişkileri (Edges) belirle.
    
    YANITINI KESİNLİKLE sadece istenen JSON şemasına uygun tek bir JSON objesi olarak ver. 
    Kesinlikle açıklama veya ek metin ekleme.
    
    JSON Şeması:
    {{
      "nodes": [
        {{"id": "N1", "text": "Ana Fikir", "type": "Topic"}},
        {{"id": "N2", "text": "Alt Kavram", "type": "SubIdea"}}
      ],
      "edges": [
        {{"id": "E1", "sourceId": "N1", "targetId": "N2", "label": "İlişki Türü"}}
      ]
    }}
    
    Analiz Edilecek Metin: "{request.text}"
    """
    
    json_response = None  # Değişkeni önceden tanımla
    
    try:
        # LLM Çağrısı
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt_text,
            config=types.GenerateContentConfig(
                response_mime_type="application/json", 
            )
        )
        
        json_response = response.text.strip()
        parsed_data = json.loads(json_response)
        
        # Log mesajı iyileştirmesi
        preview = json_response[:100] + "..." if len(json_response) > 100 else json_response
        print(f"[LOG] Gemini'den gelen JSON: {preview}")

        return JSONResponse(content={
            "success": True,
            "data": parsed_data,
            "source": "llm_analysis"
        })

    except APIError as e:
        print(f"[ERROR] Gemini API Hatası: {e}")
        raise HTTPException(status_code=500, detail=f"LLM API Hatası: {e}")
    except json.JSONDecodeError:
        error_preview = json_response[:200] if json_response else "Yanıt alınamadı"
        print(f"[ERROR] LLM'den geçersiz JSON geldi: {error_preview}")
        raise HTTPException(status_code=500, detail="LLM, istenen formatta JSON döndüremedi.")
    except Exception as e:
        print(f"[ERROR] Genel Analiz Hatası: {e}")
        raise HTTPException(status_code=500, detail=f"İç Sunucu Hatası: {e}")


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    # Uvicorn'u başlatma
    uvicorn.run("main:app", host=host, port=port, reload=True)
