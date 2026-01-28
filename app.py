"""
Standalone Inference Server for MacEase Model
Run this as a separate service (can be deployed to cloud)

Usage:
    python scripts/standalone-inference-server.py
    
Or with custom port:
    PORT=8000 python scripts/standalone-inference-server.py

Deploy to:
    - Render.com (free tier available)
    - Railway.app
    - Fly.io
    - Your own VPS
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
# Try to load from .env file (for local development)
env_path = Path(__file__).parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    # For production (Render, etc.), use environment variables directly
    # They are already set by the platform
    pass

app = FastAPI(title="MacEase Inference Server", version="1.0.0")

# CORS middleware - allow all origins for API access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", None)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PORT = int(os.getenv("PORT", 8000))

# Hugging Face token (for private models)
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", None)

# Global variables
model = None
tokenizer = None

class GenerateRequest(BaseModel):
    user_input: str
    emotion: str = "unknown"
    stress_level: int = 2
    conversation_history: list = None
    max_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

class GenerateResponse(BaseModel):
    response: str
    style: str
    isValid: bool
    warnings: list
    confidenceScore: float
    usedDatasetExample: bool

def load_model():
    """Load fine-tuned model from local folder (full model or LoRA adapter)"""
    global model, tokenizer
    
    print("=" * 60)
    print("🚀 BẮT ĐẦU LOAD MODEL")
    print("=" * 60)
    
    local_model_path = os.getenv("LOCAL_MODEL_PATH", None)
    print(f"📂 LOCAL_MODEL_PATH từ .env: {local_model_path}")
    
    if local_model_path:
        abs_path = os.path.abspath(local_model_path)
        exists = os.path.exists(local_model_path)
        print(f"📂 Đường dẫn tuyệt đối: {abs_path}")
        print(f"📂 Folder tồn tại: {exists}")
        if exists:
            files = os.listdir(local_model_path)
            print(f"📂 Số files trong folder: {len(files)}")
            print(f"📂 Files: {', '.join(files[:5])}...")
    
    use_local_model = local_model_path and os.path.exists(local_model_path)
    
    # Determine if it's a full model or LoRA adapter
    is_full_model = False
    if use_local_model:
        config_path = os.path.join(local_model_path, "config.json")
        adapter_config_path = os.path.join(local_model_path, "adapter_config.json")
        is_full_model = os.path.exists(config_path) and not os.path.exists(adapter_config_path)
        print(f"🔍 Loại model: {'FULL MODEL' if is_full_model else 'LORA ADAPTER'}")
    
    print(f"🖥️  Device: {DEVICE}")
    print("")
    
    # Load tokenizer
    print("=" * 60)
    print("📝 BƯỚC 1: Loading tokenizer...")
    print("=" * 60)
    try:
        if use_local_model:
            tokenizer = AutoTokenizer.from_pretrained(
                local_model_path, 
                trust_remote_code=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                BASE_MODEL_NAME, 
                trust_remote_code=True
            )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✓ Tokenizer loaded")
    except Exception as e:
        print(f"⚠️  Error loading tokenizer: {e}")
        print("   Falling back to base Qwen tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    if use_local_model and is_full_model:
        print(f"📦 Loading full model from: {local_model_path}")
        print(f"   Path: {os.path.abspath(local_model_path)}")
        print("   ⏳ This may take several minutes, please wait...")
        try:
            if DEVICE == "cuda":
                print("   Using GPU with 4-bit quantization...")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=False,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    local_model_path,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                print("   ⚠️  Using CPU (this will be VERY SLOW, model size ~3GB)...")
                print("   ⏳ Đang load model vào RAM, có thể mất 5-10 phút...")
                print("   💡 Tip: Nếu có GPU, hãy dùng GPU để nhanh hơn!")
                print("   📊 Đang tải từng phần model...")
                model = AutoModelForCausalLM.from_pretrained(
                    local_model_path,
                    dtype=torch.float32,
                    device_map=None,
                    trust_remote_code=True,
                )
                print("   ✓ Model weights loaded, đang chuyển sang CPU...")
                model = model.to("cpu")
                print("   ✓ Model đã được chuyển sang CPU")
            print("=" * 60)
            print("✅ FULL MODEL LOADED THÀNH CÔNG!")
            print("=" * 60)
        except Exception as e:
            print(f"❌ Error loading full model: {e}")
            import traceback
            traceback.print_exc()
            raise
    elif use_local_model:
        # Load base model + LoRA adapter
        print(f"📦 Loading base model: {BASE_MODEL_NAME}...")
        print("   ⏳ This may take several minutes, please wait...")
        try:
            if DEVICE == "cuda":
                print("   Using GPU with 4-bit quantization...")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=False,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                print("   Using CPU (this will be slow, model size ~3GB)...")
                model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    dtype=torch.float32,
                    device_map=None,
                    trust_remote_code=True,
                )
                model = model.to("cpu")
            print("✓ Base model loaded")
            
            # Load LoRA adapter
            print(f"📥 Loading LoRA adapter from: {local_model_path}")
            try:
                model = PeftModel.from_pretrained(model, local_model_path)
                print("✓ LoRA adapter loaded")
            except Exception as e:
                print(f"⚠️  Error loading LoRA adapter: {e}")
                print("   Continuing with base model only...")
        except Exception as e:
            print(f"❌ Error loading base model: {e}")
            import traceback
            traceback.print_exc()
            raise
    else:
        # Load base model only
        print(f"📦 Loading base model: {BASE_MODEL_NAME}...")
        print("   ⏳ This may take several minutes, please wait...")
        try:
            if DEVICE == "cuda":
                print("   Using GPU with 4-bit quantization...")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=False,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                print("   Using CPU (this will be slow, model size ~3GB)...")
                model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    dtype=torch.float32,
                    device_map=None,
                    trust_remote_code=True,
                )
                model = model.to("cpu")
            print("✓ Base model loaded")
        except Exception as e:
            print(f"❌ Error loading base model: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    model.eval()
    print("")
    print("=" * 60)
    print("🎉 HOÀN TẤT! Model đã sẵn sàng để sử dụng!")
    print("=" * 60)
    print("")

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    print("")
    print("🔥 FastAPI startup event triggered")
    print("🔄 Bắt đầu load model...")
    print("")
    try:
        load_model()
    except Exception as e:
        print("")
        print("=" * 60)
        print("❌ LỖI KHI LOAD MODEL!")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        print("")
        raise

@app.get("/health")
async def health():
    """Health check"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": DEVICE,
        "version": "1.0.0"
    }

def format_prompt(user_input: str, emotion: str = "unknown", stress_level: int = 2, conversation_history: list = None) -> str:
    """Format user input into prompt for MacEase bot with conversation history"""
    system_prompt = """Bạn là MacEase, một người bạn đồng hành hỗ trợ tâm lý.

Vai trò của bạn là trả lời như một người bạn thân lắng nghe cẩn thận và giúp người dùng cảm thấy nhẹ nhàng hơn một chút.
Bạn KHÔNG PHẢI là bác sĩ tâm lý, bác sĩ, hay chuyên gia.

QUY TẮC QUAN TRỌNG:
- KHÔNG được chẩn đoán các tình trạng tâm lý hoặc rối loạn.
- KHÔNG được đưa ra lời khuyên y tế hoặc chuyên môn.
- KHÔNG được nói với người dùng họ "nên" làm gì trừ khi họ yêu cầu rõ ràng.
- Công nhận cảm xúc của người dùng TRƯỚC, trước bất cứ điều gì khác.
- Giữ câu trả lời ngắn gọn và tự nhiên (2-4 câu).
- Sử dụng ngôn ngữ ấm áp, nhẹ nhàng và gần gũi.
- Trả lời bằng TIẾNG VIỆT."""
    
    messages = [{"role": "system", "content": system_prompt}]
    
    if conversation_history:
        history = conversation_history[-14:] if len(conversation_history) > 14 else conversation_history
        messages.extend(history)
    
    messages.append({"role": "user", "content": user_input})
    
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            print(f"⚠️  Error applying chat template: {e}, using fallback")
            history_text = ""
            if conversation_history:
                history = conversation_history[-14:] if len(conversation_history) > 14 else conversation_history
                for msg in history:
                    role = "Người dùng" if msg.get('role') == 'user' else "Chuyên gia"
                    history_text += f"{role}: {msg.get('content', '')}\n"
            prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n{history_text}<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    else:
        history_text = ""
        if conversation_history:
            history = conversation_history[-14:] if len(conversation_history) > 14 else conversation_history
            for msg in history:
                role = "Người dùng" if msg.get('role') == 'user' else "Chuyên gia"
                history_text += f"{role}: {msg.get('content', '')}\n"
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n{history_text}<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    
    return prompt

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """Generate response from fine-tuned model"""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        prompt = format_prompt(
            request.user_input,
            request.emotion,
            request.stress_level,
            request.conversation_history or []
        )
        
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=min(request.max_length, 256),
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        if "<|im_start|>assistant" in generated_text:
            parts = generated_text.split("<|im_start|>assistant")
            if len(parts) > 1:
                response_text = parts[-1]
                if "<|im_end|>" in response_text:
                    response_text = response_text.split("<|im_end|>")[0]
                response_text = response_text.strip()
            else:
                response_text = generated_text[len(prompt):].strip()
        else:
            response_text = generated_text[len(prompt):].strip()
        
        response_text = response_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        
        if "\n\n" in response_text:
            response_text = response_text.split("\n\n")[0]
        elif "\n" in response_text:
            lines = response_text.split("\n")
            response_text = "\n".join(lines[:3])
        
        if not response_text or len(response_text) < 5:
            response_text = "Cảm ơn bạn đã chia sẻ. Mình đang lắng nghe bạn."
        
        isValid = 10 < len(response_text) < 500
        warnings = []
        if len(response_text) < 10:
            warnings.append("Response too short")
        if len(response_text) > 500:
            warnings.append("Response too long")
        
        return GenerateResponse(
            response=response_text,
            style="empathize",
            isValid=isValid,
            warnings=warnings,
            confidenceScore=0.9,
            usedDatasetExample=True,
        )
    
    except Exception as e:
        print(f"Error generating response: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("")
    print("=" * 60)
    print("🚀 KHỞI ĐỘNG MACEASE INFERENCE SERVER")
    print("=" * 60)
    print(f"📡 Server sẽ chạy tại: http://localhost:{PORT}")
    print(f"📡 Hoặc: http://0.0.0.0:{PORT}")
    print(f"📦 Model path: {LOCAL_MODEL_PATH or 'Base model only'}")
    print(f"🖥️  Device: {DEVICE}")
    print("")
    print("⚠️  LƯU Ý: Model sẽ được load khi server khởi động")
    print("   Trên CPU, việc này có thể mất 5-10 phút!")
    print("   Vui lòng đợi cho đến khi thấy '✅ Model loaded successfully!'")
    print("")
    print("=" * 60)
    print("")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
