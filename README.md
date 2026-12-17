# Telco müşteri kaybı analizi

7.043 müşterinin 1.869’u ayrılmış (%26,54). Aylık sözleşmeli ve abonelik süresi en fazla 12 ay olan müşteriler, tüm ayrılanların %54,8’ini oluşturuyor (1.024 / 1.869).

| Sözleşme | Müşteri | Ayrılan | Ayrılma oranı |
|---|---:|---:|---:|
| Aylık | 3.875 | 1.655 | %42,71 |
| Bir yıllık | 1.473 | 166 | %11,27 |
| İki yıllık | 1.695 | 48 | %2,83 |

[Analiz defterini aç](notebook/churn_eda.ipynb) · [Veri dosyası](notebook/data/Telco-Customer-Churn.csv)

Defteri Jupyter ile açıp tüm hücreleri sırayla çalıştırın. Analiz için pandas ve matplotlib yeterli. Kimlik tekilliği, eksik toplam ücretler ve grup toplamları kontrol edilir. Oranlar bu veri setini betimler. Sözleşmenin nedensel etkisini veya model başarısını ölçmez.

## Proje bileşenleri

- Yeniden kullanılabilir EDA yardımcıları: `src/utils.DataFrameUtils`
- Temiz ön işleme (ColumnTransformer) ve model seçimi (GridSearch)
- Script tabanlı EDA / eğitim: `notebook/eda.py` ve `notebook/model_trainer.py`
- İnteraktif arayüz: Streamlit (`streamlit_app.py`)

## Hızlı Başlangıç (Yerelde Çalıştırma)

1) Bağımlılıkları kurun (önerilen Python 3.10):

```bash
pip install -r requirements.txt
```

2) (İsteğe bağlı) EDA çalıştırın:

```bash
python notebook/eda.py
```

3) Modeli eğitin (artefaktlar oluşturulur):

```bash
python notebook/model_trainer.py
```

Bu adım sonunda:
- `best_model.pkl`: Eğitim pipeline + en iyi sınıflandırıcı
- `artifacts/metrics.json`: accuracy, precision, recall, f1, roc_auc
- `artifacts/feature_importance.png`: En önemli 30 özellik grafiği

4) Streamlit arayüzünü başlatın:

```bash
streamlit run streamlit_app.py
```

Tarayıcıda açılan sayfadan özellikleri girerek tahmin ve (mümkünse) olasılık çıktısını görebilirsiniz.

Notlar (Kurulum/Troubleshooting):
- XGBoost/CatBoost/LightGBM kurulumu bazı ortamlarda ek araçlar gerektirebilir. Kurulumda sorun yaşarsanız `notebook/model_trainer.py` içindeki GridSearch adaylarını geçici olarak daraltabilirsiniz (ör. yalnızca RandomForest/LogReg).
- Windows’ta sanal ortam (virtualenv/conda) kullanmanız tavsiye edilir.

## GridSearch ve Metrikler

Eğitim scripti küçük bir GridSearch ile en iyi modeli seçer (RandomForest/LogReg/XGB/CatBoost). Aşağıdaki metrikler kaydedilir:
- accuracy, precision, recall, f1, roc_auc (artifacts/metrics.json)
- özellik önemi grafiği (artifacts/feature_importance.png)

## Test ve CI

Lokal test:

```bash
pip install pytest
pytest -q
```

GitHub Actions üzerinde her push’ta lint (yumuşak) ve testler çalıştırılır.
