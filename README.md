# Jobwise

**CV – İş İlanı Uyum Analizi ve Kaynak Gösterimli CV Revizyon Asistanı.** Jobwise, sentetik/anonim bir CV'yi hedef iş ilanı ve O*NET meslek rehberleriyle karşılaştırır, eksik becerileri bulur ve her öneriyi retrieval çıktısındaki bir `chunk_id` ile kaynaklandırır.

| Ekip üyesi | Rol | Ana çıktılar |
| --- | --- | --- |
| Harun Ulukaya | Kişi 1: Veri ve Retrieval | `retrieval/`, altın set, ablation, context'li eğitim verisi, citation ölçümü |
| Hüsna Öçmaz | Kişi 2: Model ve Fine-tuning | `training/` QLoRA pilotu ve ana koşusu, base vs QLoRA karşılaştırması |
| Muhammet Emin Saçıntı | Kişi 3: Orkestrasyon ve Uygulama | `app/` LangGraph akışı, parser, arayüz, sentetik CV'ler, ölçüm scriptleri, `tests/` |

## Mimari

```
CV (PDF/DOCX/TXT) + İş ilanı
   └─ parse ─> beceri_cikarimi ─> retrieval ─> gap_analizi ─> revizyon_onerisi ─> sema_dogrulama ─┐
                                  (BM25 + FAISS → RRF → BGE)                       ▲   (hata)        │
                                                                                   └── repair (≤2) ◄─┤
                                                                         kural tabanlı fallback ◄────┘
   └─> Pydantic JobwiseReport (JSON, citation'lı) ─> Streamlit arayüzü
```

- `app/graph.py` LangGraph `StateGraph`'ı kurar; `langgraph` yoksa aynı kontrol akışını sıralı çalıştırır.
- `sema_dogrulama` düğümü hem Pydantic şemasını hem de kaynakları denetler: her citation'ın `chunk_id`'si modele verilen bağlamda olmalı, `source` eşleşmeli, alıntı parçada birebir geçmeli; `matched_skills` CV'de yazmalı (plan 5.4).
- Aynı düğüm içeriği de denetler (`content_problems`): eksik beceri CV'de zaten geçiyorsa veya hedef ilanda istenmiyorsa, revizyon CV'de olmayan bir beceri ya da sayı ekliyorsa ("yalnızca gerçekten varsa" gibi koşullu öneriler hariç) veya özet eksik bir beceriyi "vurgula" diyorsa rapor reddedilir. Uyum skorunu ve eşleşen beceri listesini model değil akış hesaplar.
- Hata varsa hata listesiyle model en fazla 2 kez yeniden çağrılır, sonra kural tabanlı yedek rapor üretilir. Böylece demo her zaman geçerli, kaynaklı bir rapor gösterir.
- Kullanıcının yapıştırdığı ilan, bağlama `user_posting` kimlikli ek bir parça olarak girer; ilana dair iddialar ilanın kendisine atıf yapabilir.

## Kurulum

Python 3.12 önerilir.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

İlk hibrit retrieval çağrısı iki ONNX modelini (multilingual-e5-small, bge-reranker-base) Hugging Face'ten indirip `.jobwise-cache/` altına koyar.

## Uygulamayı çalıştırma

```powershell
.\.venv\Scripts\python -m streamlit run app/ui.py
```

Kenar çubuğundan bir demo senaryosu seç (Veri Mühendisi, Bilgi Güvenliği Analisti, BT Proje Yönetimi) veya kendi CV'ni (PDF/DOCX/TXT) yükleyip ilanı yapıştır. Sekmeler: beceri analizi, revizyon önerileri, kaynak tablosu, JSON indirme, akış izi (düğüm süreleri ve retry sayısı).

Terminalden:

```powershell
.\.venv\Scripts\python -m app.graph data/demo/data_engineer/cv.docx data/demo/data_engineer/job.txt
```

### Rapor üreticisi seçenekleri

| `--generator` | Açıklama |
| --- | --- |
| `rule` (varsayılan) | Çevrimdışı, deterministik ve kaynaklı rapor; LLM yedeği olarak da kullanılır. |
| `ollama:qwen2.5:7b` | Yerel Ollama sunucusu (`ollama pull qwen2.5:7b`). GPU'suz makinede çalışır ama yavaştır (CPU'da bir rapor ~20–25 dk; `JOBWISE_OLLAMA_TIMEOUT` ile süre sınırı ayarlanır). QLoRA adapter GGUF'a çevrilirse aynı yol kullanılır. |
| `hf-qlora` / `hf-base` | Qwen2.5-7B-Instruct 4-bit + `outputs/adapter` QLoRA adapter'ı (GPU, transformers/peft/bitsandbytes). |

## Testler ve ölçümler

```powershell
.\.venv\Scripts\python -m pytest tests -q                 # 74 test: parser, beceri, citation, içerik kontrolleri, repair/fallback, Ollama/HF yolları, olumsuz ifadeler, bozuk dosyalar, arayüz
.\.venv\Scripts\python -m app.gen_synthetic_cvs            # 40 sentetik CV + 3 demo senaryosu
.\.venv\Scripts\python -m app.eval_e2e                     # uçtan uca başarı oranı, ortalama süre, retry sayısı
.\.venv\Scripts\python -m app.eval_json base=base.jsonl qlora=qlora.jsonl   # JSON/şema/citation (aynı script)
.\.venv\Scripts\python -m app.filter_dataset data/hybrid/pilot/train.jsonl temiz.jsonl  # model_validate filtresi
.\.venv\Scripts\python -m app.review_outputs outputs/e2e/runs-rule.jsonl outputs/e2e/runs-hf-base.jsonl outputs/e2e/runs-hf-qlora.jsonl outputs/e2e/runs-ollama.jsonl  # iddia düzeyinde hallucination incelemesi
.\.venv\Scripts\python -m app.replay_checks outputs/e2e/pilot/runs-hf-qlora.jsonl  # eski koşuları güncel kontrollerle yeniden sınar
.\.venv\Scripts\python -m training.review_targets --sample 32   # eğitim hedeflerinin kalite kontrolü (%10+)
.\.venv\Scripts\python -m retrieval.agreement                  # altın set: iki etiketçi uyumu (Cohen's kappa) ve metrikler
```

Son uçtan uca koşu (kural tabanlı üretici, hibrit retrieval, 3 demo + 12 sentetik CV): 15/15 başarı, 0 retry, 244 citation'ın tamamı bağlamda. İçerik kontrolleri açıkken Colab T4'te hf-qlora 8/8, hf-base 3/8 kendi geçerli raporunu üretti; base'in kalan 5 senaryosu kaynaklı yedek rapora düştü. [Özet](outputs/e2e/) · [Demo ve sunum rehberi](report/Demo_ve_Sunum_Rehberi.md) · [Proje raporu](report/Jobwise_Proje_Raporu.pdf) · [İngilizce sunum](report/Jobwise_Presentation_EN.pptx) · [Konuşma planı](report/Jobwise_Konusma_Plani.pdf)

### Değerlendirme sonuçları

| Değerlendirme | Sonuç | Dosya |
| --- | --- | --- |
| **QLoRA ana koşusu** (8 senaryo, içerik kontrolleri açık) | Geçerli model raporu: QLoRA 8/8, base 3/8 · ilk denemede 3/8 ve 0/8 · ilk çıktıda desteklenen revizyon 47/47 ve 2/10 | `outputs/e2e/summary-hf-*.json`, `outputs/review/*-main-first.*` |
| QLoRA ana eğitimi (230 örnek, 2 epoch, T4) | Doğrulama kaybı 0,796 → 0,011; 116 adım, 51 dk | `outputs/qlora-main/` |
| Pilot hallucination incelemesi (26 rapor, 359 iddia) | Desteksiz iddia: kural %0 · hf-qlora %9,5 · Ollama %15,4 · hf-base %21,7 | `outputs/review/` |
| Eğitim verisi kalite kontrolü | 44/320 örnek (%13,8) elle incelendi; olgusal hata yok, revizyon hedefleri kopya | `outputs/hybrid-citation/target_quality_*` |
| Altın set ikinci etiketleme (kör, LLM yardımlı) | Uyum %84,9 · Cohen's κ 0,53; hibrit > BM25 her etiket setinde | `outputs/gold_agreement.json`, `outputs/retrieval_metrics-by_annotator.csv` |
| Pilot, base vs QLoRA (5'er koşu, eski doğrulama) | İlk çıktı şeması 4/5 vs 5/5; tam doğrulama 4/5 vs 3/5 | `outputs/e2e/pilot/` |

Manuel kararlar `outputs/review/manual_verdicts.csv` dosyasındadır ve Claude yardımıyla verilmiştir; ekip son onayı vermelidir. Ana koşuda kabul edilen 11 model raporu da aynı şekilde okundu (`outputs/review/manual_verdicts-main.csv`): QLoRA'da 135 iddianın 3'ü, base'de 30 iddianın 1'i desteksiz. Eğitim hedeflerini kural tabanlı üretici yazdığı için QLoRA onun biçimini öğrenir; 8 senaryo genelleme için küçüktür.

**Adapter ağırlıkları:** repoda yok (≈160 MB). `training/Jobwise_QLoRA_Main.ipynb` yeniden üretir; paylaşılan kopya bağlantısı: _(Drive/HF bağlantısı eklenecek)_.

## QLoRA ana koşusu

```powershell
.\.venv\Scripts\python -m training.make_targets         # data/main: 230 eğitim / 30 doğrulama / 25 test, ilana göre ayrılmış
.\.venv\Scripts\python -m training.make_main_notebook   # training/Jobwise_QLoRA_Main.ipynb (kod ve veri içinde)
```

Hedefler, uygulamadaki kural tabanlı üreticinin zengin çıktısıdır (tüm eksikler, önem dereceleri, koşullu öneriler). Eğitim istemi ile uygulamadaki `hf-*` istemi aynı koddan gelir (`build_compact_messages`). Demo ilanları ve `data/synthetic_cvs` eğitimde kullanılmaz. Defteri Colab'a yükle, T4 GPU seç, tümünü çalıştır; `jobwise_main_results.zip` içindeki `outputs/adapter` klasörünü repoya kopyala.

## Repo yapısı

```
schemas.py            Pydantic sözleşmesi (RetrievedChunk, RetrievalResult, JobwiseReport)
retrieval/            Kişi 1: chunking, BM25, FAISS+E5, RRF, BGE rerank, eval, add_context, eval_citation
training/             Kişi 2: QLoRA pilotu; ana koşu: make_targets, qlora_main, make_main_notebook
app/                  Kişi 3: parsers, skills, citation, generators, nodes, graph, ui,
                      gen_synthetic_cvs, filter_dataset, eval_json, eval_e2e
tests/                pytest (mock retriever + mock LLM)
data/                 raw, processed, gold_set, synthetic_cvs, demo, train/hybrid/pilot, main (ana QLoRA koşusu)
outputs/              metrikler, ablation grafiği, QLoRA ve e2e sonuçları
report/               rapor, sunum anlatımı, demo rehberi
```

Tüm CV'ler sentetiktir; repoda gerçek kişisel veri veya gizli anahtar yoktur.

## Veri ve retrieval (Kişi 1)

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

`outputs/bm25_baseline.csv` yerelde ölçülen sözcüksel referanstır. Tam deney `outputs/retrieval_metrics-*.csv`, dört satırlık `outputs/retrieval_ablation.csv` ve `outputs/retrieval_ablation.png` üretir. `--profile all` ile tam ablation diğer iki parça boyutu için de çalıştırılabilir. İkinci etiketleme `data/gold_set-second_annotator.jsonl` içinde; uyum ve metrikler için `python -m retrieval.agreement`. İnsan etiketçi için boş şablon: `data/gold_review_template.jsonl`. Citation ölçümü, aynı örnek kimliğine sahip `retrieved_context` ve `report` çiftlerini okur.

```powershell
python -m retrieval.eval_citation predictions.jsonl outputs/citation --reviews reviews.jsonl
```

`--reviews` isteğe bağlıdır. İnceleme dosyasında satırlar `key` ve `support` alanlarını kullanır. Kararlar `supported`, `unsupported` veya `unclear` olabilir. Citation kimliği, kaynak adresi ve varsa alıntı otomatik doğrulanır. İçerik desteği için script insan kararlarını okur ve inceleme kapsamını raporlar.

`python -m retrieval.report_format predictions.jsonl` JSON ve Pydantic şema uyumunu ölçer. Eğitim hedeflerini ayrıca doğrulamak için `--training`, geçersiz kayıtları ayıklamak için `--filtered temiz.jsonl` kullanılabilir. 320 hibrit pilot hedefi bu doğrulamadan geçti.
`python -m retrieval.pilot_guard predictions.jsonl guarded.jsonl` komutu, pilotun yapılandırılmış girdileri için çıktı şemasını ve kaynak bağlarını doğrular. Her satırda `id`, `cv_text`, `job_text`, `retrieved_context` ve modelin `report` alanı bulunur. Çıktı, `mode` alanında model ile yedek yolu ayırt eder. İlanın eşleşen beceri kanıtı yoksa inceleme için hata döner.
[Colab](https://colab.research.google.com/) üzerinden `training/Jobwise_QLoRA_Pilot.ipynb` dosyasını yükle. Ücretsiz T4 GPU çalışma zamanı seç ve tüm hücreleri çalıştır. Defter hibrit bağlamlı örneklemi kendi içinde taşır ve Qwen2.5-7B için sekiz adımlık QLoRA pilotunu başlatır. Koşu tamamlanınca adapter, loss grafiği, base ve QLoRA tahminleri ve citation inceleme kayıtları bir ZIP içinde oluşur. Ücretsiz GPU tahsisi Colab kapasitesine bağlıdır.

[Yöntem, kaynaklar ve sunum notları](report/Harun_Retrieval_Raporu.md)
