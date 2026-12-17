# Jobwise retrieval ve kaynak doğruluğu

Harun’un sorumluluğu, CV ile ilanı analiz edecek modele ilgili kanıt parçalarını ulaştırmak ve bu kanıtların kullanımını ölçmektir. Projede İngilizce veri seçildi. Corpus 16 meslek profili ve Hugging Face’ten alınan 40 yapılandırılmış ilan kaydından oluşur. İlanlar veri ağırlıklıdır ve kaynak veri seti rol ile beceri alanlarını sunar. [Veri kaynakları ve lisanslar](../data/SOURCES.md)

## Yöntem

1. **Temizleme ve parçalara ayırma.** Metinde Unicode ve boşluklar normalleştirildi. Bölüm sınırları korunarak 90/15, 140/30 ve 220/45 kelimelik boyut/örtüşme kombinasyonları oluşturuldu. Her parçaya kimlik, kaynak, tür, sektör ve bölüm bilgisi eklendi. Varsayılan 140/30, karşılaştırmadan önce belirlendi.
2. **Aday bulma.** BM25, sorguyla ortak sözcüklere sıklığa göre ağırlık verir. Hazır multilingual E5, sorgu ve parçaları ortak vektör uzayına taşır. FAISS, normalize edilmiş vektörleri iç çarpım ile sıralar. Embedding modeli proje kapsamında eğitilmez.
3. **Sıralamaları birleştirme.** RRF, her arama yönteminde üstte gelen parçalara daha yüksek ağırlık verir. Her sıra katkısı `1 / (60 + sıra)` olarak hesaplanır. Karşılaştırma için iki skorun min–max normalize edilmiş yüzde 50–50 karışımı da vardır.
4. **Yeniden sıralama.** BGE, ilk 20 adayın her birini sorguyla birlikte okur ve yeni bir ilgi puanı üretir. Uygulama varsayılan olarak bu listenin ilk 5 parçasını alır. [E5 model kartı](https://huggingface.co/intfloat/multilingual-e5-small) · [BGE model kartı](https://huggingface.co/BAAI/bge-reranker-base)

## Değerlendirme

35 sorunun 25’i ayrı ayrı yazıldı, 10’u sentetik CV anlatımı biçiminde şablonlandı. İlk etiketleme meslek kodunu ve doğrudan kanıt içeren bölümü belirledi. Aynı bölümdeki parçalar, profil bazında ayrı kimliklere eşlendi. Bu, bir ön değerlendirmedir. İki kişilik bağımsız etiketleme ve uyuşmazlık incelemesi ekip çalışması olarak açık duruyor. [Bağımsız inceleme formu](../data/gold_review_template.jsonl) Sorgular meslek profillerine odaklıdır ve ilan-özel retrieval performansını ölçmez.

Recall@5, ilgili olarak etiketlenen parçaların ne kadarının ilk beş içinde bulunduğunu ölçer. Örneğin üç ilgili parçadan ikisi ilk beşteyse Recall@5, 2/3 olur. MRR ilk doğru kaynağın sırasına odaklanır. İlk doğru parça üçüncü sıradaysa sorgunun katkısı 1/3’tür. Sonuçlar sorgular üzerinden ortalanır.

| BM25 parça/örtüşme | Parça sayısı | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 90/15 | 168 | 0,257 | 0,421 | 0,524 | 0,693 | 0,464 |
| 140/30 | 151 | 0,276 | 0,505 | 0,590 | 0,795 | 0,481 |
| 220/45 | 136 | 0,271 | 0,529 | 0,614 | 0,843 | 0,462 |

Bu BM25 koşusunda 220/45, ilk beş ve ilk on içinde daha yüksek hatırlama sağladı. 140/30, ilk doğru parçayı ortalama olarak daha yukarı yerleştirdi. Her profilde ilgili parça sayısı değişebildiği için profiller arası hatırlama farkı parça tanımına duyarlıdır. [BM25 ölçümleri](../outputs/bm25_baseline.csv)

## Dört yöntemli ablation

Dört sıralama hattı aynı 151 parça ve 35 sorgu üzerinde ölçüldü. Ağırlıklı füzyon, RRF’ye alternatif olarak ayrıca tabloda yer alır.

| Yöntem | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0,276 | 0,505 | 0,590 | 0,795 | 0,481 |
| FAISS + E5 | 0,305 | 0,700 | 0,843 | 0,929 | 0,577 |
| Hibrit RRF | 0,362 | 0,690 | 0,857 | 0,929 | 0,614 |
| Hibrit RRF + BGE | 0,448 | 0,638 | 0,833 | 0,876 | 0,656 |
| Ağırlıklı füzyon | 0,362 | 0,762 | 0,871 | 0,943 | 0,627 |

RRF, BM25’e göre Recall@5’i yaklaşık 26,7 yüzde puan artırdı. BGE eklenince MRR 0,614’ten 0,656’ya yükseldi ve Recall@5 0,857’den 0,833’e düştü. Bu örneklemde BGE, ilk doğru kanıtı daha yukarı taşıdı. İlk beşte en çok ilgili parçayı ağırlıklı füzyon topladı. Dense girdisine başlık ve bölüm bilgisi de eklendi. Bu sonuçlar tüm yöntemlerin uygulamadaki yapılandırmalarını karşılaştırır. [Tam ölçüm tablosu](../outputs/retrieval_metrics-medium.csv) · [Ablation grafiği](../outputs/retrieval_ablation.png)

### Parça boyutu BGE sonucunu değiştirdi

| Parça/örtüşme | Hibrit + BGE Recall@5 | Hibrit + BGE MRR |
| --- | ---: | ---: |
| 90/15 | 0,767 | 0,644 |
| 140/30 | 0,833 | 0,656 |
| 220/45 | 0,929 | 0,652 |

220/45 profili bu ön sette en yüksek BGE Recall@5 değerini verdi. 140/30, MRR’de az farkla öndeydi. Uygulama ve pilot sabit kimlikleriyle 140/30 profilini kullanıyor. Parça sayısı ve etiketlerin kapsamı profile göre değiştiği için bu farklar bağımsız etiketleme sonrasında tekrar ölçülmelidir. [Kısa profil](../outputs/retrieval_metrics-short.csv) · [Uzun profil](../outputs/retrieval_metrics-long.csv)

## Eğitim girdileri ve citation

320 sentetik CV–ilan varyasyonu 256 eğitim, 32 doğrulama ve 32 test girdisine bölündü. Aynı CV ve ilan grubunun varyantları aynı bölümdedir. Hibrit pilot girdileri, ilanın metni ve sentetik CV grubunun ortak birincil becerisiyle getirilen ilk beş kaynak parçasını içerir. Varyantlar farklı CV metinleri kullanabildiği için hedef JSON, her varyantın kendi becerilerine bakar. [Hibrit eğitim girdileri](../data/hybrid/context/train.jsonl) Şablon hedefleri CV’de var olan becerileri korur, veri kaynağının beceri etiketleriyle eşleşmeyi raporlar ve eksik becerileri adayın önceki deneyimi gibi yazmaz.

Citation ölçümü iki soruyu ayrı raporlar. Birincisi, kaynak kimliği modele verilen parçalarda bulunuyor mu ve varsa alıntı birebir geçiyor mu? İkincisi, parçanın içeriği iddiayı destekliyor mu? İkinci soru için script incelenebilir bir iddia–kanıt listesi çıkarır. Şablon hedeflerin test bölümünde 32 raporun 82 citation’ının tamamı kaynak kimliği ve kaynak adresi denetimini geçti. Sekiz rapordan seçilen 22 citation ayrıca içerik açısından incelendi ve 22’si bu incelemede ilgili iddiayı destekledi. Diğer 60 citation’ın içerik desteği için değerlendirme kaydı yok. Bu sayılar pilot veri üretiminin tutarlılığını gösterir. Eğitilmiş modelin citation kalitesi için model çıktıları gerekir. [Citation ölçümleri](../outputs/hybrid-citation/citation_summary.json)

Örneğin sentetik bir Data Engineer CV’si yalnızca Python deneyimi gösteriyorsa ve ilanın kaynak parçasında Python ile Qlik listeleniyorsa, Python eşleşen beceri ve Qlik eksik beceri olarak kaydedilir. CV revizyonunda adayın mevcut Python projesi korunur. Raporun Qlik iddiası, ilanın beceri listesini içeren parçaya bağlanır.

## QLoRA pilotunun deney düzeni

Google Colab’da Tesla T4 üzerinde Qwen2.5-7B-Instruct, 4-bit NF4 ve çift nicemleme ile yüklendi. LoRA adapter parametreleri `r=16`, `alpha=32` ve `dropout=0.05` olarak ayarlandı. Öğrenme hızı `2e-4`, mikro batch boyutu 1 ve gradyan biriktirme sayısı 4 olarak belirlendi. 32 eğitim girdisi ile 8 optimizasyon adımı planlandı. Doğrulama ve testte ayrı CV ve ilan grupları kullanıldı. Eğitim kaybı hedef JSON’un token’ları üzerinden hesaplanır. Eğitim girdisinin token’ları kayıp hesabından çıkarılır.

Dört test ilanında aynı CV, aynı getirilen kaynaklar ve aynı üretim sınırı iki koşula da uygulanır. Temel model koşusunda aynı nicemlenmiş modelin LoRA adapter’ı devre dışıdır. QLoRA koşusunda adapter etkindir. Karşılaştırmada ham çıktının JSON olarak ayrıştırılması, Pydantic rapor şemasına uyumu ve kullanılan kaynakların doğrulanması ayrı ölçülür. Geçerli rapor çıkmayan örnekler citation ölçümünün paydasına girmez. Bu nedenle citation oranları mutlaka geçerli rapor adedi ve citation sayısıyla birlikte okunmalıdır.

Eğitim kaybı, modelin eğitimde gördüğü hedef token’lara ne kadar olasılık verdiğini gösterir. Doğrulama kaybı ayrılmış dört örnekte hesaplanır. İki kayıp da test yanıtlarındaki kaynak ve içerik doğruluğundan ayrı ölçümlerdir. Sonraki aşamada genelleme iddiası için daha çok ayrılmış test ilanı ve bağımsız içerik incelemesi gerekir.

### QLoRA sonuçları ve çıktı denetimi

Tesla T4 koşusu sekiz optimizasyon adımında tamamlandı. Eğitim kaybı 1,1654’ten 0,0801’e indi. Koşu ortalaması 0,4269 ve dört ayrılmış doğrulama örneğinin kaybı 0,0700 oldu. Eğitim döngüsü yaklaşık 11 dakika 48 saniye sürdü. Bu ölçümler modelin denetimli hedef metnine uyumunu gösterir. Testte eksiksiz bir şema ve kanıtlı öneri üretme başarısı ayrı ölçüldü. [Eğitim loss grafiği](../outputs/qlora-pilot/training_loss.png)

| Ham pilot ölçümü | Base | QLoRA |
| --- | ---: | ---: |
| Ayrıştırılabilir JSON | 4/4 | 3/4 |
| Pydantic şemasına uyan rapor | 0/4 | 0/4 |
| Geçerli citation oranı | Ölçülemedi | Ölçülemedi |

Base, farklı alan adlarını `JobwiseReport` üst nesnesine yerleştirdi. Üst nesneyi açmak şema uyumunu düzeltmedi. QLoRA’da eksik revizyon alanları, bazı boş citation listeleri ve bir çıktıda JSON sonrasında ek veri görüldü. İki kol için de şemaya uyan rapor bulunmadığından ham pilotun citation oranının paydası yoktur. [Ham karşılaştırma](../outputs/qlora-pilot/comparison_public.json)

Yapılandırılmış pilot girdilerinin çıktı denetimi, şemayı ve eldeki parça kimliklerini doğrular. Verilen CV olgularına aykırı öneriler ya da kanıta bağlanmayan yanıtlar, ilan ve CV’nin açık beceri alanlarından üretilen bir yedek rapora yönlendirilir. Dört test girdisinin 4/4’ünde geçerli yedek rapor ve 10/10 doğrulanmış citation elde edildi. Uydurma kimlik, CV’de bulunmayan öneri metni ve eksik kanıt kontrolleri doğrulandı. Yedek yolun kullanımını ayrıca kaydettim. Bu ölçüm adapter başarısı hanesine yazılmaz. [Yedek yol test özeti](../outputs/qlora-pilot/guarded_fallback_summary.json)

### Açık JSON şemasıyla tekrar test

Aynı dört örnek, aynı ağırlıklar, aynı retrieval bağlamı ve aynı 560 token üst sınırıyla iki modele de açık JSON şeması verilerek tekrar çalıştırıldı.

| Ölçüm | Base | QLoRA |
| --- | ---: | ---: |
| Ayrıştırılabilir JSON | 3/4 | 4/4 |
| Şemaya uyan rapor | 3/4 | 4/4 |
| Kaynak adresi, kimliği ve varsa alıntısı doğrulanan citation | 9/9 | 11/11 |
| İçerik desteği açık olan citation | 5/9 | 5/11 |
| Desteksiz / belirsiz citation | 3 / 1 | 6 / 0 |
| Koruma katmanından sonra geçerli rapor | 4/4 | 4/4 |
| Koruma katmanında kullanılan yedek rapor | 4/4 | 4/4 |
| Yedek raporların kaynak kontrolü | 10/10 | 10/10 |

Örneğin QLoRA, SQL ve Power BI’ı iki hedef ilanda eksik beceri saydı. Atıf yapılan parçalar bağlamdaydı, fakat başka ilanlara aitti. QLoRA’nın dört revizyonu ile base modelin üç geçerli raporundaki revizyonlar CV’de bulunmayan beceriler ekliyordu. İçerik desteği, hedef ilan ve CV olgularına birlikte bakılarak tek inceleme geçişinde değerlendirildi.

Base modelin bir çıktısı 560 token sınırına ulaştı ve JSON olarak ayrıştırılamadı. QLoRA’nın açık istemdeki şema üstünlüğü bu dört örnekle sınırlıdır. Ek eğitim adımı uygulanmadı. Eğitim kaybı zaten düşüktü ve gözlenen sorunlar arasında çıktı alanları, hedef ilan seçimi ve CV olgularına bağlılık vardı. [Açık şema ölçümleri](../outputs/qlora-contract/comparison_public.json) · [İçerik incelemesi](../outputs/qlora-contract/content_review.csv)
## Sunum akışı

- **Sorun.** Bir CV revizyon önerisini göstermek yeterli değil. Kullanıcı önerinin hangi ilana ya da meslek kaynağına dayandığını görebilmeli.
- **Demo.** Veri bilimi sorusu için `python -m retrieval.demo "Which occupation extracts insights from large data collections with statistical and computational methods?" --doc-type career_guide` komutunu çalıştır. Ekranda `rank`, `chunk_id`, metin ve kaynak adresini göster. Aynı kimliğin rapordaki citation alanına nasıl girdiğini açıkla.
- **Sonuç.** Recall@5 için “etiketlediğimiz ilgili parçaların ne kadarı ilk beşte?” de. MRR için “ilk doğru parça ne kadar yukarıda?” de. Sonuçları 35 soruluk ön değerlendirme olarak tanıt.
- **Eğitim.** QLoRA, 7B modelin ana ağırlıklarını 4-bit biçimde yükler ve küçük LoRA adapter’ını günceller. Sekiz adımlık Colab pilotu GPU, veri biçimi, loss kaydı ve base–adapter ölçüm zincirini sınamak için hazırlanmıştır. Pilot, model üstünlüğüne karar vermek için çok küçüktür. [QLoRA ve bitsandbytes](https://huggingface.co/docs/transformers/v4.51.3/quantization/bitsandbytes)

## Sunumda kullanabileceğin kısa anlatım

> Benim görevim, model cevap vermeden önce kullanabileceği kanıtları bulmak ve ölçmekti. Meslek profillerini ve ilanların beceri alanlarını parçalara ayırdım. Her parçanın kimliği ve kaynak adresi var. BM25 sorgudaki kelimelere bakıyor. E5 ve FAISS, sözcükler farklı olsa da benzer anlamdaki parçaları buluyor. RRF iki listenin sırasını birleştiriyor. BGE ilk 20 adayı sorguyla birlikte okuyup ilk beşi yeniden seçiyor.
>
> 35 sorguda RRF ile ilk beşteki ilgili parça oranı yaklaşık yüzde 59’dan 86’ya çıktı. BGE ilk doğru kaynağı daha yukarı taşıdı, ama ilk beşteki toplam ilgili parça oranı biraz düştü. Bu yüzden iki metriğe de baktım. Son olarak sentetik CV–ilan örneklerine bulunan parçaları ekledim. Model bir beceriyi eksik gösterdiğinde, rapordaki parça kimliğiyle kullanıcının o iddianın kaynağına dönmesini sağlıyoruz.
