# MacEase Inference Server

Inference server cho MacEase mental health chatbot.

## Environment Variables

- `LOCAL_MODEL_PATH`: Path to model folder (default: `./model/mental-demo-full1`)
- `PORT`: Port to run server (Render tự động set, không cần config)

## Deploy lên Render

Xem file `DEPLOY_RENDER.md` trong project chính để biết hướng dẫn chi tiết.

## Local Development

```bash
pip install -r requirements.txt
python app.py
```

Server sẽ chạy tại `http://localhost:8000`
