# main.py (Python Backend Kök Dizini)

import os
import uvicorn
import whisper
import tempfile
import json
import asyncio # Asenkron işlemleri yönetmek için
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv # <-- EKSİK OLAN İMPORT EKLENDİ

# GEMINI İMPORTLARI
from google import genai
from google.genai import types 
from google.genai.errors import APIError 

# Pydantic Modeli: Yazılı metin girişi için veri yapısı
class TextRequest(BaseModel):
    text: str

# .env dosyasını yükle (GEMINI_API_KEY, PORT ve HOST için)
load_dotenv()

# FastAPI uygulamasını başlat
app = FastAPI()

# --- Global Değişkenler ---
model = None
client = None

# WHISPER MODELİNİ YÜKLEME (1. HAFTA)
try:
    print("Whisper model yükleniyor (small)...")
    # Python'ın ana döngüsünü engellememek için senkron işlemi bir Executor'da çalıştırmak gerekir, 
    # ancak model yükleme genellikle tek seferliktir ve başlatma sırasında yapılır.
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

    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, file.filename)
    
    try:
        content = await file.read()
        with open(temp_file_path, "wb") as f:
            f.write(content)

        print(f"[LOG] Dosya kaydedildi: {temp_file_path}")

        # Whisper transkripsiyonu (Senkron işlem, ana döngüyü engellememesi için Executor'da çalıştırılır)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: model.transcribe(temp_file_path))
        transcript = result["text"]
        print(f"[LOG] Transkripsiyon tamamlandı: {transcript[:50]}...")

        return JSONResponse(content={
            "success": True,
            "transcript": transcript,
            "language": result.get("language", "unknown")
        })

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
        
        print(f"[LOG] Gemini'den gelen JSON (İlk 100 karakter): {json_response[:100]}...")

        return JSONResponse(content={
            "success": True,
            "data": parsed_data, # Yapılandırılmış Node ve Edge verisi
            "source": "llm_analysis"
        })

    except APIError as e:
        print(f"[ERROR] Gemini API Hatası: {e}")
        raise HTTPException(status_code=500, detail=f"LLM API Hatası: {e}")
    except json.JSONDecodeError:
        print(f"[ERROR] LLM'den geçersiz JSON geldi: {json_response}")
        # Hatanın nedenini terminalde görmeniz için LLM yanıtını da loglayın
        print(f"[ERROR] LLM Yanıt Metni: {json_response}") 
        raise HTTPException(status_code=500, detail="LLM, istenen formatta JSON döndüremedi.")
    except Exception as e:
        print(f"[ERROR] Genel Analiz Hatası: {e}")
        raise HTTPException(status_code=500, detail=f"İç Sunucu Hatası: {e}")


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    # Uvicorn'u başlatma
    uvicorn.run("main:app", host=host, port=port, reload=True)