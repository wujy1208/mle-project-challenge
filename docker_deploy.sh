docker build -t ai-model:latest .

docker run -itd -p 6000:6000 -v ./model:/app/model --name ai-model-container ai-model:latest