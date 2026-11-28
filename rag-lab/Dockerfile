
# 1. Start with Python 3.12 on Linux
FROM python:3.12-slim

# 2. Set the application directory
WORKDIR /app

# 3. Install Python dependencies
COPY requirements.txt .
RUN python -m pip install \
    --timeout 300 \
    --retries 10 \
    --no-cache-dir \
    -r requirements.txt

# 4. Copy the RAG application
COPY . .

# 5. Make Gradio accessible outside the container
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# 6. Document the application port
EXPOSE 7860

# 7. Start PDF Intelligence Lab
CMD ["python", "pdf_chat_app.py"]
