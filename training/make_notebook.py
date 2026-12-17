"""Bundle the pilot code and a small public/synthetic data slice into Colab."""
import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "pilot")
    args = parser.parse_args()
    files = {str(path.as_posix()): (ROOT / path).read_text(encoding="utf-8") for path in (
        Path("schemas.py"), Path("retrieval/__init__.py"), Path("retrieval/io.py"),
        Path("retrieval/eval_citation.py"), Path("training/qlora_pilot.py"),
    )}
    rng = random.Random(4312)
    retrieval_methods = set()
    for split, limit in (("train", 48), ("val", 12), ("test", 12)):
        filename = f"data/pilot/{split}.jsonl"
        lines = (args.data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        retrieval_methods.update(json.loads(line)['retrieval_method'] for line in lines)
        rng.shuffle(lines)
        if not lines:
            raise ValueError(f"No pilot rows for {split}")
        files[filename] = "\n".join(lines[:limit]) + "\n"
    method_label = ', '.join(sorted(retrieval_methods))
    packed = b64encode(gzip.compress(json.dumps(files).encode(), mtime=0)).decode()
    chunks = "\n".join(f"    {packed[start:start + 100]!r}" for start in range(0, len(packed), 100))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"colab": {"name": "Jobwise QLoRA Pilot"}, "accelerator": "GPU",
                     "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [
            markdown("# Jobwise · QLoRA pilot\n\n"
                     "Ücretsiz Colab'da T4 GPU seç ve **Tümünü çalıştır**. Defter sentetik CV, açık kaynak ilan "
                     "alanları ve retrieval bağlamı içeren küçük bir örnek paketini içerir. "
                     f"Retrieval yöntemi: {method_label}. Qwen2.5-7B-Instruct için 8 optimizasyon adımı uygular ve aynı ayrılmış örneklerde "
                     "base ile adapter çıktısını karşılaştırır.\n\n"
                     "Paketler PyPI'den, model Hugging Face'ten indirilir. Varsa model indirme uyarılarında "
                     "GPU durumunu ve hücre çıktısını kontrol et. Çıktı ZIP'i adapter, eğitim kaybı, "
                     "tahminler ve citation inceleme satırlarını içerir."),
            code("import torch\nassert torch.cuda.is_available(), 'Çalışma zamanı türünden ücretsiz T4 GPU seç.'\n"
                 "print(torch.cuda.get_device_name())"),
            code("%pip -q install transformers==4.51.3 accelerate==1.6.0 peft==0.15.2 bitsandbytes==0.49.2 pydantic==2.11.9"),
            code("import base64, gzip, json\nfrom pathlib import Path\n\n"
                 "bundle = (\n" + chunks + "\n)\n"
                 "root = Path('/content/jobwise_pilot')\n"
                 "for name, content in json.loads(gzip.decompress(base64.b64decode(bundle))).items():\n"
                 "    file = root / name\n    file.parent.mkdir(parents=True, exist_ok=True)\n"
                 "    file.write_text(content, encoding='utf-8')\n"
                 "print('Pilot dosyaları hazır.')"),
            code("import subprocess, sys\n\n"
                 "subprocess.run([sys.executable, '-u', '-m', 'training.qlora_pilot'], cwd=root, check=True)"),
            code("from IPython.display import Image, display\n\n"
                 "result = root / 'outputs' / 'qlora-pilot'\n"
                 "print((result / 'comparison.json').read_text(encoding='utf-8'))\n"
                 "display(Image(filename=str(result / 'training_loss.png')))\n"
                 "# ZIP indirmek için aşağıdaki iki satırın başındaki # işaretini kaldır.\n"
                 "# from google.colab import files\n"
                 "# files.download(str(result.with_suffix('.zip')))"),
        ],
    }
    for index, cell in enumerate(notebook["cells"], start=1):
        cell["id"] = f"jobwise-{index:02}"
    path = ROOT / "training" / "Jobwise_QLoRA_Pilot.ipynb"
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path.name)


if __name__ == "__main__":
    main()
