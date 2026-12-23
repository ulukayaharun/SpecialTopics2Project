"""Pack the current project and data/main into one self-contained Colab notebook.

    python -m training.make_main_notebook      # training/Jobwise_QLoRA_Main.ipynb
"""
import base64
import io
import json
import zipfile

from retrieval.io import ROOT

PATTERNS = ("schemas.py", "app/*.py", "retrieval/*.py", "training/*.py", "data/raw/*.jsonl",
            "data/processed/chunks-medium.jsonl", "data/main/*.jsonl", "data/synthetic_cvs/*", "data/demo/*/*.txt",
            "outputs/indexes/medium-*", "outputs/review/manual_verdicts.csv")
PACKAGES = ("faiss-cpu==1.13.2 onnxruntime tokenizers pydantic langgraph transformers==4.51.3 accelerate==1.6.0 "
            "peft==0.15.2 bitsandbytes==0.49.2")


def cell(kind, source, number):
    base = {"cell_type": kind, "metadata": {}, "source": source, "id": f"main-{number:02}"}
    return base | ({"outputs": [], "execution_count": None} if kind == "code" else {})


def main():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for pattern in PATTERNS:
            for path in sorted(ROOT.glob(pattern)):
                info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
    packed = base64.b64encode(buffer.getvalue()).decode()
    lines = "\n".join(packed[start:start + 4000] for start in range(0, len(packed), 4000))
    cells = [
        ("markdown", "# Jobwise · QLoRA ana koşu\n\nT4 GPU seç, **Tümünü çalıştır**. Kod ve veri defterin içindedir. "
                     "Eğitim 2 epoch sürer (T4'te yaklaşık 50 dakika, en fazla 120), ardından base ve QLoRA aynı uygulama akışında "
                     "3 demo + 5 sentetik CV üzerinde karşılaştırılır. Toplam yaklaşık 2 saat sürer; sekme açık kalmalı."),
        ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\nPACKED = '''\n" + lines + "\n'''\n"
                 "import base64, io, os, zipfile\nos.makedirs('/content/jobwise', exist_ok=True)\n"
                 "zipfile.ZipFile(io.BytesIO(base64.b64decode(PACKED))).extractall('/content/jobwise')\n"
                 "%cd /content/jobwise\n!wc -l data/main/*.jsonl"),
        ("code", f"!pip install -q {PACKAGES} 2>&1 | tail -3"),
        ("code", "!python -u -m training.qlora_main --max-minutes 120 --epochs 2"),
        ("code", "!zip -qr /content/jobwise_main_results.zip outputs/adapter outputs/qlora-main && ls -la /content/*.zip"),
        ("code", "!python -u -m app.eval_e2e --generator hf-qlora --synthetic-pairs 5"),
        ("code", "!python -u -m app.eval_e2e --generator hf-base --synthetic-pairs 5"),
        ("code", "!python -m app.eval_json base=outputs/e2e/raw-hf-base.jsonl qlora=outputs/e2e/raw-hf-qlora.jsonl "
                 "--output outputs/e2e/model_comparison.csv\n!cat outputs/e2e/model_comparison.csv\n"
                 "!cat outputs/qlora-main/training_summary.json outputs/e2e/summary-hf-*.json"),
        ("code", "!zip -qr /content/jobwise_main_results.zip outputs/adapter outputs/qlora-main outputs/e2e\n"
                 "!zip -qr /content/jobwise_main_small.zip outputs/qlora-main outputs/e2e\n!ls -la /content/*.zip"),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"accelerator": "GPU", "colab": {"name": "Jobwise_QLoRA_Main.ipynb", "gpuType": "T4"},
                             "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
                "cells": [cell(kind, source, number) for number, (kind, source) in enumerate(cells)]}
    path = ROOT / "training" / "Jobwise_QLoRA_Main.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path.name, round(path.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
