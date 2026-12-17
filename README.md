# Jobwise veri ve retrieval

Jobwise, sentetik bir CV ile iş ilanını karşılaştıracak uygulama için kaynak parçaları getirir. Bu çalışma Harun’un veri, retrieval, değerlendirme ve citation görevlerini içerir. QLoRA defteri, ekip eğitimine hazırlık için küçük bir pilot koşu sağlar.

## Kurulum ve çalıştırma

Python 3.12 önerilir. Ham corpus ve hazırlanan örnekler proje klasöründedir.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m retrieval.gold
.\.venv\Scripts\python -m retrieval.eval
.\.venv\Scripts\python -m retrieval.lexical
```

İlk tam deney, Hugging Face’ten iki ONNX modelini indirir. Modeller `.jobwise-cache/` altında kalır. Ham kaynakları yeniden çekmek için `python -m retrieval.collect` çalıştırılır. Model bağımlılıkları olmadan BM25 ölçmek için Pydantic kurulduktan sonra `python -m retrieval.lexical` yeterlidir.

## Uygulama ekibine teslim

```python
from retrieval import retrieve

result = retrieve(
    "Which role focuses on protecting computer networks?",
    top_k=5,
    doc_types=["career_guide"],
)
print(result.model_dump_json(indent=2))
```

`RetrievedChunk` ve `RetrievalResult`, planın 5.1 bölümündeki alanları kullanır. `chunk_id` kimliği parça profiline bağlıdır. Aynı rapor ve indeks için aynı corpus ve parça profili kullanılmalıdır.

`data/hybrid/context/{train,val,test}.jsonl` dosyaları rastgele ayrılmış 40 sentetik CV grubunun 320 CV–ilan varyasyonunu içerir. Ayrım CV ve ilan grubuna göre yapılır. Bunlar eğitim ekibinin kendi CV’leri gelene kadar kullanılabilecek sentetik girdilerdir. Yeni örneklerde her JSONL satırında `id`, `cv_text` ve `job_text` bulunur.

```powershell
python -m retrieval.add_context input.jsonl enriched.jsonl
python -m retrieval.prepare_pilot --group-query --output-name hybrid
```

İkinci komut, 40 sentetik CV grubunda her ilanın metni ve CV’nin ortak birincil becerisiyle hibrit bağlamı yeniden üretir. Genel `add_context` komutu, CV’nin metnini sorguya katar. `data/train` ve `data/pilot` dizinleri BM25 referans koşusunu içerir. `data/hybrid/pilot/` verisindeki cevaplar şablonla üretilir ve Pydantic ile doğrulanır. Final eğitim hedefleri için Hüsna’nın hedef JSON üretimi ve ekip kalite kontrolü gerekir.

## Ölçüm ve Colab

`outputs/bm25_baseline.csv` yerelde ölçülen sözcüksel referanstır. Tam deney `outputs/retrieval_metrics-*.csv`, dört satırlık `outputs/retrieval_ablation.csv` ve `outputs/retrieval_ablation.png` üretir. `--profile all` ile tam ablation diğer iki parça boyutu için de çalıştırılabilir. Bağımsız ikinci etiketleme için `data/gold_review_template.jsonl` ve `data/processed/chunks-medium.jsonl` dosyalarını kullan. Citation ölçümü, aynı örnek kimliğine sahip `retrieved_context` ve `report` çiftlerini okur.

```powershell
python -m retrieval.eval_citation predictions.jsonl outputs/citation --reviews reviews.jsonl
```

`--reviews` isteğe bağlıdır. İnceleme dosyasında satırlar `key` ve `support` alanlarını kullanır. Kararlar `supported`, `unsupported` veya `unclear` olabilir. Citation kimliği, kaynak adresi ve varsa alıntı otomatik doğrulanır. İçerik desteği için script insan kararlarını okur ve inceleme kapsamını raporlar.

`python -m retrieval.report_format predictions.jsonl` JSON ve Pydantic şema uyumunu ölçer. Eğitim hedeflerini ayrıca doğrulamak için `--training`, geçersiz kayıtları ayıklamak için `--filtered temiz.jsonl` kullanılabilir. 320 hibrit pilot hedefi bu doğrulamadan geçti.
`python -m retrieval.pilot_guard predictions.jsonl guarded.jsonl` komutu, pilotun yapılandırılmış girdileri için çıktı şemasını ve kaynak bağlarını doğrular. Her satırda `id`, `cv_text`, `job_text`, `retrieved_context` ve modelin `report` alanı bulunur. Çıktı, `mode` alanında model ile yedek yolu ayırt eder. İlanın eşleşen beceri kanıtı yoksa inceleme için hata döner.
[Colab](https://colab.research.google.com/) üzerinden `training/Jobwise_QLoRA_Pilot.ipynb` dosyasını yükle. Ücretsiz T4 GPU çalışma zamanı seç ve tüm hücreleri çalıştır. Defter hibrit bağlamlı örneklemi kendi içinde taşır ve Qwen2.5-7B için sekiz adımlık QLoRA pilotunu başlatır. Koşu tamamlanınca adapter, loss grafiği, base ve QLoRA tahminleri ve citation inceleme kayıtları bir ZIP içinde oluşur. Ücretsiz GPU tahsisi Colab kapasitesine bağlıdır.

[Yöntem, kaynaklar ve sunum notları](report/Harun_Retrieval_Raporu.md)
