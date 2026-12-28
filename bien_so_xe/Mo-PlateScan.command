#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if curl -fsS --max-time 2 http://127.0.0.1:8765/api/cau-hinh | grep -q '"models"'; then
    open http://127.0.0.1:8765/
else
    exec .venv/bin/python app.py --mo
fi
