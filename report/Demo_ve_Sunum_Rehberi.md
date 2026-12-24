# Jobwise – Demo ve Sunum Rehberi

## Demo öncesi kontrol (5 dk)

```powershell
.\.venv\Scripts\python -m pytest tests -q          # 32 passed görmelisin
.\.venv\Scripts\python -m streamlit run app/ui.py  # tarayıcıda http://localhost:8501
# .venv yoksa (paketler .jobwise-deps içindeyse):
# $env:PYTHONPATH = ".jobwise-deps"; py -3.12 -m streamlit run app/ui.py --global.developmentMode false
```

İlk analizde retrieval modelleri belleğe yüklendiği için ~10 sn sürer; sunumdan önce bir senaryoyu bir kez çalıştırıp "ısıt". İnternet gerekmez (modeller `.jobwise-cache/` içinde). Kural tabanlı üretici seçili kalsın: GPU veya Ollama gerektirmez.

## Sunum akışı (önerilen ~10 dk)

1. **Sorun (1 dk).** CV önerisi vermek kolay; önerinin neye dayandığını göstermek zor. Jobwise her eksik beceriyi ve her revizyon önerisini kaynak parçaya (`chunk_id`) bağlar.
2. **Mimari (2 dk).** README'deki şema: parse → beceri çıkarımı → hibrit retrieval (BM25 + FAISS → RRF → BGE) → gap analizi → revizyon önerisi → şema doğrulama → (hata) repair ≤ 2 → fallback. Çıktı Pydantic `JobwiseReport`.
3. **Retrieval sonuçları (2 dk).** `outputs/retrieval_ablation.png`: Recall@5 BM25 0,590 → Hibrit RRF 0,857; BGE ile MRR 0,614 → 0,656 (35 soruluk ön set).
4. **Canlı demo (4 dk).** Aşağıdaki 3 senaryo.
5. **Model ve sınırlılıklar (1 dk).** QLoRA pilotu ve dürüst sonuçlar (aşağıda).

## Üç demo senaryosu

Kenar çubuğunda **Demo senaryosu** listesinden seç → **Analiz et**.

| Senaryo | Sektör | Beklenen uyum | Gösterilecek nokta |
| --- | --- | ---: | --- |
| Veri Mühendisi | Veri | 67/100 | CV'de Python yok → kritik eksik. Citation hem ilana (`user_posting`) hem corpus'taki bir Hugging Face ilanına (`hf_…`) gider. |
| Bilgi Güvenliği Analisti | Siber güvenlik | 47/100 | "Risk assessment" eksikliği O*NET Information Security Analysts görev parçasına (`onet_15-1212.00_…`) bağlanır; alıntı birebir kaynaktan. |
| BT Proje Yönetimi Uzmanı | İş / yönetim | 74/100 | Yüksek uyum; Agile ve risk assessment kritik eksik, PMP yalnızca "artı". Önem derecesi ilan cümlesinden ("required" / "a plus") çıkarılır. |

Her senaryoda gösterilecek sekmeler:
- **Beceri analizi:** eksik beceriyi aç → ilandaki kanıt cümlesi + 📎 kaynak + alıntı.
- **Revizyon önerileri:** üstü çizili özgün CV cümlesi → önerilen metin. Jobwise CV'de olmayan deneyimi uydurmaz; eksik beceri için "yalnızca gerçekten varsa ekle, yoksa kurs/proje planla" der.
- **Kaynaklar:** modele verilen tüm parçalar, rerank skoru ve hangisine atıf yapıldığı.
- **Akış izi:** LangGraph düğümleri, süreleri, retry sayısı.
- **Ek gösterim:** `data/demo/data_engineer/cv.docx` dosyasını yükleyerek DOCX parser'ını göster.

## Değerlendirme tablosu (sunumda gösterilecek sayılar)

| Bileşen | Metrik | Sonuç | Dosya |
| --- | --- | --- | --- |
| Retrieval | Recall@5 / MRR (Hibrit RRF + BGE) | 0,833 / 0,656 | `outputs/retrieval_metrics-medium.csv` |
| Uçtan uca | Başarı oranı (şema + citation doğrulaması) | 15/15 | `outputs/e2e/summary-rule.json` |
| Uçtan uca | Ortalama süre / retry | 1,55 sn (önbellekli) / 0 | aynı |
| Citation | Bağlamda bulunan citation | 244/244 | `python -m app.eval_json rule=outputs/e2e/runs-rule.jsonl` |
| Model | Açık şemayla ayrıştırılabilir JSON (base / QLoRA) | 3/4 / 4/4 | `outputs/qlora-contract/comparison_public.json` |
| Model | Şemaya uyan rapor (base / QLoRA) | 3/4 / 4/4 | aynı |
| Model | İçerik desteği açık citation (base / QLoRA) | 5/9 / 5/11 | `outputs/qlora-contract/content_review.csv` |
| **QLoRA ana koşusu** (Colab T4, içerik kontrolleri açık) | Geçerli model raporu / yedek (hf-base · hf-qlora) | 3/8 / 5 · 8/8 / 0 | `outputs/e2e/summary-hf-*.json` |
| **QLoRA ana koşusu** | İlk çıktıda desteklenen revizyon (hf-base · hf-qlora) | 2/10 · 47/47 | `outputs/review/hallucination_summary-main-first.json` |
| **QLoRA ana koşusu** | Kabul edilen raporlarda desteksiz iddia, elle okuma (hf-base · hf-qlora) | 1/30 · 3/135 | `outputs/review/manual_verdicts-main.csv` |
| Pilot LLM (Colab T4, eski doğrulama) | Geçerli rapor, yedek (hf-base / hf-qlora) | 5/5, 0 / 5/5, 0 | `outputs/e2e/pilot/` |
| Pilot LLM (Colab T4, eski doğrulama) | İlk çıktı şeması · ilk denemede tam doğrulama | 4/5 · 4/5 / 5/5 · 3/5 | `outputs/e2e/pilot/` |
| Pilot LLM (Colab T4, eski doğrulama) | Ortalama süre · rapor başına citation | 196 sn · 7,2 / 137 sn · 3,2 | aynı |
| Ollama qwen2.5:7b (CPU) | Güvenlik senaryosu | geçerli rapor, 1 onarım, ~24 dk | `python -m app.graph … --generator ollama:qwen2.5:7b` |
| Manuel inceleme | Desteksiz iddia (kural / qlora / Ollama / base) | %0 / %9,5 / %15,4 / %21,7 | `outputs/review/hallucination_summary.json` |
| Eğitim verisi | Elle incelenen hedef | 44/320 (%13,8), olgusal hata yok | `outputs/hybrid-citation/target_quality_summary.json` |
| Altın set | İki etiketçi uyumu | %84,9 · κ 0,53 | `outputs/gold_agreement.json` |

## Sınırlılıklar (hoca sorarsa dürüstçe)

- **QLoRA ölçümü küçük:** Ana koşu 230 sentetik örnek ve 8 senaryo. Hedefleri kural tabanlı üretici yazdığı için model onun biçimini öğrendi. İlk çıktıda, CV'de başka sözcüklerle geçen beceriyi 8 raporun 5'inde eksik saydı; onarım turu düzeltti. Pilotta (32 örnek, 8 adım) içerik daha zayıftı. Bu yüzden demo, LLM çıktısını doğrulayan ve gerekirse kural tabanlı yedeğe düşen koruma katmanıyla çalışıyor.
- **Adapter ağırlıkları repoda yok** (`outputs/adapter/` .gitignore'da); Colab notebook'u yeniden üretir. `hf-qlora` üreticisi GPU ister. `ollama:qwen2.5:7b` yolu bu makinede (GPU'suz) gerçek modelle test edildi: güvenlik senaryosunda 1 onarım turundan sonra şemaya ve citation kontrolüne uyan rapor üretti, ama CPU'da ~24 dk sürdü ve tek revizyon önerisi CV'de olmayan Splunk'ı beceri listesine eklemeyi önerdi. Bu yüzden canlı demoda kural tabanlı üretici kullanılmalı.
- **Corpus veri ağırlıklı:** 40 ilanın hepsi veri rolleri; güvenlik ve proje yönetimi senaryoları O*NET rehberleri ve kullanıcı ilanı üzerinden kaynaklanıyor. Veri Mühendisi için O*NET'te birebir meslek profili yok.
- **Altın set:** 35 soru. İkinci etiketleme kör ama LLM (Claude) yardımıyla yapıldı; κ 0,53. Uyuşmazlıkların çoğu ilk etiketlerin tek bölümle sınırlı olmasından. Hibrit > BM25 sonucu her etiket setinde korunuyor; BGE'nin RRF'ye üstünlüğü etikete duyarlı. İnsan etiketçi onayı hâlâ önerilir.
- **Manuel inceleme:** 26 rapor / 359 iddia; LLM raporlarının hepsi elle okundu. En sık LLM hatası eksik beceriyi koşulsuz beceri listesine eklemek. İnceleme kural tabanlı sözlükte bir hata da buldu (star-schema → data modeling), düzeltildi.
- **Beceri çıkarımı sözlük tabanlı** (`app/skills.py`, ~130 beceri + Türkçe eşanlamlılar): sözlükte olmayan beceriyi görmez (ör. proje yönetimi demosunda CV'deki "sprint reviews" Agile sayılmaz, Agile eksik görünür); uyum skoru ağırlıklı kapsama oranıdır (kritik 3, önemli 2, artı 1).
- **Etik / gizlilik:** Tüm CV'ler sentetik ("Synthetic Candidate NN"); gerçek kişisel veri yok. Sistem deneyim uydurmaz; öneriler kaynaksız sunulmaz.

## Olası sorular

- *Neden RRF?* Farklı ölçekteki BM25 ve kosinüs skorlarını normalize etmeden, yalnız sıralar üzerinden birleştirir (`1/(60+sıra)`).
- *Hallucination'ı nasıl önlüyorsunuz?* `sema_dogrulama` düğümü: bağlamda olmayan `chunk_id`, yanlış `source`, birebir geçmeyen alıntı veya CV'de yazmayan "eşleşen beceri" hata sayılır → model hata listesiyle 2 kez onarılır → yine olmazsa yedek rapor. `tests/test_pipeline.py::test_hallucinated_citation_is_rejected` bunu sınar.
- *LangGraph neden?* Koşullu kenar (doğrulama → repair / fallback / bitiş) ve düğüm bazında iz/süre tutmak için; akış `app/graph.py::build_graph` içinde.
