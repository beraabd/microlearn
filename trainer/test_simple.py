# test_simple.py - Test ultra basique
import socket
import sys

print("=" * 50)
print("🔧 TEST SERVEUR SIMPLE")
print(f"Python: {sys.version}")
print("=" * 50)

# Test 1: Peut-on créer un socket ?
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('0.0.0.0', 7777))
    s.close()
    print("✅ Socket création: OK")
except Exception as e:
    print(f"❌ Socket erreur: {e}")

# Test 2: FastAPI basique
print("\n🎯 Test FastAPI...")
try:
    from fastapi import FastAPI
    import uvicorn
    
    app = FastAPI()
    
    @app.get("/")
    def home():
        return {"test": "SUCCESS", "port": 7777}
    
    print("✅ FastAPI importé")
    print("🚀 Lancement sur http://localhost:7777")
    print("📌 Appuie sur Ctrl+C pour arrêter")
    
    uvicorn.run(app, host="0.0.0.0", port=7777, log_level="info")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("🔧 Installe: pip install fastapi uvicorn")
except Exception as e:
    print(f"❌ Erreur: {type(e).__name__}: {e}")