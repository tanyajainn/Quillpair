FROM python:3.11-slim
WORKDIR /worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bot.py .
COPY demo/scores.json demo/
COPY demo/*.png demo/
USER 65534:65534
CMD ["python","-B","-u","bot.py"]
