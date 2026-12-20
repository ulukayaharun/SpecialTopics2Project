# Jobwise veri kaynakları

| Corpus | Kapsam | Kaynak ve lisans |
| --- | --- | --- |
| Meslek profilleri | ABD meslek sınıflamasından 16 profil. Occupation Data, Task Statements ve Job Zones tablolarından seçildi. | O*NET® 31.0 Database, U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). [Veritabanı](https://www.onetcenter.org/database.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Lisans istisnaları](https://www.onetcenter.org/license_db.html) |
| İlanlar | Luke Barousse veri setinden 40 farklı rol ve beceri kaydı. İlan metni yerine veri setindeki yapılandırılmış başlık, beceri ve pazar alanları kullanıldı. | [Luke Barousse data_jobs veri seti](https://huggingface.co/datasets/lukebarousse/data_jobs) · [Veri seti kartında Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| CV’ler | 40 sentetik CV grubu ve 320 CV–ilan varyasyonu. İsim, kimlik, telefon ve e-posta alanı kullanılmadı. | Jobwise pilotu için üretilen örnekler. |

Jobwise, O*NET® veritabanından meslek koduna göre satır seçti, çekirdek görev cümlelerini birleştirdi ve hazırlık düzeyini bölümledi. Jobwise bu veriyi parçalara ayırdı ve kendi kaynak metadata alanlarını ekledi. USDOL/ETA bu değişiklikleri onaylamış, desteklemiş veya test etmiş değildir. O*NET® USDOL/ETA’nın ticari markasıdır.

Her ilan kaydında Hugging Face veri seti satır numarası ve satır adresi saklanır. Beceriler kaynağın otomatik çıkardığı etiketlerdir. İlanların güncel olduğu ya da etiketlerin eksiksiz biçimde özgün metni yansıttığı varsayılmaz. Meslek profilleri toplu meslek bilgisidir ve tekil ilandaki koşulların yerini tutmaz.

## Uygulama katmanı için sentetik CV'ler

`data/synthetic_cvs/` altındaki 40 CV (5 sektör × junior/mid/senior) ve `data/demo/` altındaki 3 demo senaryosu `python -m app.gen_synthetic_cvs` ile sabit tohumla üretilir. Adaylar "Synthetic Candidate NN" olarak adlandırılır; işverenler genel ifadelerdir ("a regional bank"); tüm sayılar uydurmadır. Gerçek kişisel veri yoktur. Demo ilanları (`data/demo/*/job.txt`) proje ekibi tarafından yazılmış örnek metinlerdir.
