from fastapi import FastAPI
from pydantic import BaseModel
import base64, io
from PIL import Image
import numpy as np
from deepface import DeepFace
import os
from pymongo import MongoClient
import asyncio

app = FastAPI()
MONGO_URL = os.getenv('MONGO_URL')
mongo = MongoClient(MONGO_URL)
db = mongo['attendence-system']

THRESHOLD = float(os.getenv('THRESHOLD', 5.0))

class ImagePayload(BaseModel):
    image: str  # data URL

class BatchImages(BaseModel):
    images: list[str]

def decode_data_url(data_url: str):
    header, encoded = data_url.split(',', 1)
    data = base64.b64decode(encoded)
    return Image.open(io.BytesIO(data)).convert('RGB')

def embedding_from_image_pil(img_pil: Image.Image):
    arr = np.array(img_pil)
    try:
        rep = DeepFace.represent(arr, model_name='Facenet', enforce_detection=True)[0]["embedding"]
        return np.array(rep)
    except:
        return None
    
    
@app.post('/embeddings')
async def embeddings(batch: BatchImages):
    out = []
    for d in batch.images:
        try:
            img = decode_data_url(d)
            emb = embedding_from_image_pil(img)
            if emb is None:
                out.append(None)
            else:
                out.append(emb.tolist())
        except Exception as e:
            out.append(None)
    return {'embeddings': out}

@app.post('/recognize')
async def recognize(payload: ImagePayload):
    try:
        img = decode_data_url(payload.image)
        emb = embedding_from_image_pil(img)

        if emb is None:
            print("⚠️ No face detected in the input image")
            return {"matched_user_id": None, "confidence": None, "error": "No face detected"}

        best = {'id': None, 'dist': float('inf')}
        users = db['users'].find({})

        for u in users:
            user_id = str(u['_id'])
            stored_embeddings = u.get('face_embeddings', [])
            
            for idx, stored in enumerate(stored_embeddings):
                if stored is None or len(stored) == 0:
                    continue
                stored_emb = np.array(stored)
                
                # Compute Euclidean distance
                dist = np.linalg.norm(emb - stored_emb)

                # Debug: log each distance
                print(f"User: {user_id}, Embedding #{idx}, Distance: {dist:.4f}")

                if dist < best['dist']:
                    best = {'id': user_id, 'dist': float(dist)}

        # Log best distance
        print(f"✅ Best match: {best['id']}, Distance: {best['dist']:.4f}")

        if best['dist'] < THRESHOLD:
            # Confidence as 0-1 (closer distance => higher confidence)
            confidence = 1 / (1 + best['dist'])
            print(f"🎯 User recognized: {best['id']} with confidence {confidence:.4f}")
            return {"matched_user_id": best['id'], "confidence": float(confidence)}

        print("❌ No user match found")
        return {"matched_user_id": None, "confidence": 0}

    except Exception as e:
        print("❌ Recognize error:", e)
        return {"matched_user_id": None, "confidence": 0, "error": str(e)}
