#!/bin/bash
# Load .env lalu jalankan server
set -a
source .env
set +a
uvicorn main:app --host 0.0.0.0 --port 8000
