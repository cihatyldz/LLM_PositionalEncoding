# 🧠 LLM Positional Encoding Teknikleri

Modern Dil Modellerinde Kullanılan Konumsal Kodlama (Positional Encoding) Tekniklerinin Kapsamlı Analizi ve Uygulaması

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Özellikler](#özellikler)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Positional Encoding Teknikleri](#positional-encoding-teknikleri)
- [Katkıda Bulunma](#katkıda-bulunma)
- [Lisans](#lisans)

## 🎯 Proje Hakkında

Bu proje, Large Language Model (LLM) mimarilerinde kullanılan farklı **Positional Encoding (Konumsal Kodlama)** tekniklerini detaylı bir şekilde açıklayan ve uygulayan interaktif bir Jupyter Notebook'tur. Transformer tabanlı modellerin temelini oluşturan bu teknikleri, adım adım görselleştirmeler ve kod örnekleriyle öğrenmenizi sağlar.

### 🎓 Ne Öğreneceksiniz?

- Positional Encoding'in neden kritik olduğunu
- 7 farklı PE tekniğinin çalışma prensiplerini
- Embedding, Attention ve Decoder mekanizmalarının birlikte çalışmasını
- Temperature, Top-k ve Top-p sampling stratejilerini
- Transformer mimarisinin temel bileşenlerini

## ✨ Özellikler

### 🔢 7 Farklı Positional Encoding Tekniği

1. **Sinusoidal Encoding** - Orijinal Transformer'daki trigonometrik yaklaşım
2. **Learned Absolute** - Öğrenilebilir pozisyon embeddinglari
3. **Relative Encoding** - T5 stilinde göreceli pozisyon kodlaması
4. **RoPE (Rotary Position Embedding)** - Dönme matrisleri ile pozisyon kodlama
5. **ALiBi (Attention with Linear Biases)** - Doğrudan attention skorlarına bias ekleme
6. **ConvPos** - Konvolüsyonel pozisyon kodlama
7. **NoPE (Baseline)** - Pozisyon kodlaması olmadan karşılaştırma

### 🏗️ Mimari Bileşenler

- **Embedding Katmanları** - Kelimelerin vektör temsillerine dönüştürülmesi
- **Attention Mekanizması** - Query, Key, Value ile odaklanma
- **Decoder** - Adım adım cümle üretimi
- **Sampling Stratejileri** - Temperature, Top-k, Top-p

### 📊 Görselleştirmeler

- Attention ağırlık haritaları
- Pozisyon kodlama vektörlerinin visualizasyonu
- Her tekniğin embedding'lere etkisi
- Adım adım decoder çıktıları

## 🚀 Kurulum

### Gereksinimler

```bash
Python 3.7+
PyTorch 2.0+
NumPy
Matplotlib
Seaborn
```

### Adım Adım Kurulum

1. Repository'yi klonlayın:
```bash
git clone https://github.com/kullaniciadi/LLM_PositionalEncoding.git
cd LLM_PositionalEncoding
```

2. Gerekli kütüphaneleri yükleyin:
```bash
pip install torch numpy matplotlib seaborn
```

3. Jupyter Notebook'u başlatın:
```bash
jupyter notebook LLM_PositionalEncoding.ipynb
```

## 💻 Kullanım

### Google Colab'da Çalıştırma

Notebook, Google Colab'da A100 GPU ile test edilmiştir. Hızlı başlangıç için:

1. Notebook'u Google Colab'a yükleyin
2. Runtime → Change runtime type → Hardware accelerator: GPU (A100 önerilir)
3. Cell'leri sırayla çalıştırın

### Yerel Olarak Çalıştırma

```python
# Örnek kullanım
import torch
import torch.nn as nn

# Notebook içindeki kodları import ederek kullanabilirsiniz
# Her PE tekniği için ayrı örnekler mevcuttur
```

## 📚 Positional Encoding Teknikleri

### Kategori 1: Vektör Modifikasyonu Yapan Yöntemler

Bu yöntemler, kelimelerin embedding vektörlerini attention mekanizmasına girmeden önce değiştirir:

#### 1️⃣ Sinusoidal Encoding
```python
# Sin ve Cos fonksiyonları kullanarak pozisyon bilgisi
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
**Avantajlar:** Herhangi bir uzunluktaki dizilere genelleştirilebilir

#### 2️⃣ Learned Absolute Encoding
```python
# Öğrenilebilir embedding matrisi
self.pos_embedding = nn.Embedding(max_seq_length, d_model)
```
**Avantajlar:** Veri setine özel optimize edilebilir

#### 3️⃣ RoPE (Rotary Position Embedding)
```python
# Query ve Key vektörlerini dönme matrisi ile döndürme
Q_rotated = rotate(Q, position)
K_rotated = rotate(K, position)
```
**Avantajlar:** Göreceli pozisyonları koruyan geometrik yaklaşım

#### 4️⃣ Convolutional Position Encoding
```python
# 1D konvolüsyon ile pozisyon bilgisi
conv_pos = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
```
**Avantajlar:** Yerel bağlam bilgisini yakalar

### Kategori 2: Attention Skorunu Modifiye Eden Yöntemler

Bu yöntemler embedding'lere dokunmaz, attention skorlarına doğrudan bias ekler:

#### 5️⃣ ALiBi (Attention with Linear Biases)
```python
# Attention skorlarına doğrudan bias
attention_scores = attention_scores + alibi_bias
```
**Avantajlar:** Ekstra parametre gerektirmez, uzun dizilere iyi genelleşir

#### 6️⃣ Relative Position Encoding (T5 Style)
```python
# Query-Key arasındaki göreceli mesafeye göre bias
relative_bias = learned_bias[relative_position]
```
**Avantajlar:** Pozisyonlar arası ilişkileri modeller

### Kategori 3: Baseline

#### 7️⃣ NoPE (No Positional Encoding)
**Amaç:** Pozisyon kodlamasının etkisini karşılaştırma için baseline

## 🔬 Deneysel Sonuçlar

Notebook içerisinde her teknik için:
- ✅ Adım adım implementasyon
- ✅ Görsel karşılaştırmalar
- ✅ Performans analizleri
- ✅ Ara çıktı örnekleri

## 📖 Ek Kaynaklar

### Akademik Makaleler

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Orijinal Transformer makalesi
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Train Short, Test Long: Attention with Linear Biases (ALiBi)](https://arxiv.org/abs/2108.12409)
- [Exploring the Limits of Transfer Learning with T5](https://arxiv.org/abs/1910.10683)

### İlgili Projekte

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)

## 🤝 Katkıda Bulunma

Katkılarınız projeyi geliştirmek için değerlidir! Katkıda bulunmak için:

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/YeniOzellik`)
3. Değişikliklerinizi commit edin (`git commit -m 'Yeni özellik eklendi'`)
4. Branch'inizi push edin (`git push origin feature/YeniOzellik`)
5. Pull Request açın

## 📝 Lisans

Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakın.

## 👨‍💻 Yazar

Bu proje, LLM teknolojilerini Türkçe olarak açıklamak ve öğretmek amacıyla hazırlanmıştır.

## 🌟 Destek

Projeyi faydalı bulduysanız ⭐ vermeyi unutmayın!

## 📧 İletişim

Sorularınız veya önerileriniz için:
- Issue açabilirsiniz
- Pull Request gönderebilirsiniz

---

**Not:** Bu notebook, eğitim amaçlı hazırlanmıştır ve Positional Encoding tekniklerini anlamak isteyenler için detaylı bir kaynak sunmayı hedefler.
