# 💊 İlaç – Kan Değeri Apriori Analizi Dashboard

Bu proje, **hastaların ilaç kullanımı ile laboratuvar değerlerindeki değişiklikler** arasındaki
ilişkileri **Apriori birliktelik kuralları** ile analiz eden bir **Streamlit dashboardu**dur.

## 🎯 Amaç
- İlaç kullanımına bağlı olası biyokimyasal değişimleri keşfetmek
- Farmakovijilans benzeri veri madenciliği yaklaşımı geliştirmek
- Klinik veriler üzerinde açıklanabilir kural tabanlı analiz yapmak

## 📊 Kullanılan Yöntemler
- Apriori algoritması
- Association Rule Mining (Support, Confidence, Lift)
- Zaman pencereli epizod tanımı (ilaç öncesi / sonrası)
- Sürekli lab değerlerinden kategorik klinik flag üretimi

## 🧪 Kullanılan Veriler
- Synthea tarafından üretilmiş sentetik hasta verileri
- Gerçek hasta verisi **kullanılmamıştır**

## 🖥️ Dashboard Özellikleri
- Dinamik Apriori parametre ayarları
- İlaç filtresi
- Support–Confidence–Lift görselleştirmesi
- Kuralların otomatik **Türkçe klinik açıklamaları**

## 🚀 Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py

- `apriori_drug_lab.py`: Streamlit arayüzü olmadan,
  komut satırından çalıştırılabilen çekirdek analiz kodu.
