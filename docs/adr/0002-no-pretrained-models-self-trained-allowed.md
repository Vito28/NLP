# 2. "Tanpa model" = tanpa model pretrained; model yang dilatih sendiri boleh

Tanggal: 2026-12-02
Status: Diterima

## Konteks

Syarat awal proyek adalah "NLP + IR tanpa menggunakan model sekalipun". Dalam diskusi, pemilik proyek memperjelas bahwa yang dilarang adalah **mengambil model yang sudah ada** (LLM, sentence-transformers, word2vec/fastText pretrained, model spaCy, dsb.). Melatih model sendiri dari dataset proyek diperbolehkan jika meningkatkan akurasi.

## Keputusan

- Dilarang: model/embedding pretrained apa pun, API LLM, dan bobot yang tidak dilatih dari data proyek ini.
- Boleh: library algoritmik (NLTK stemmer/stopword/BLEU, Sastrawi, scikit-learn vectorizer & metrik, rouge-score) dan model klasik yang **dilatih sendiri** dari Knowledge Base proyek (mis. Naive Bayes, Logistic Regression, Linear SVM di atas fitur BoW).
- Komponen Information Retrieval (BoW + cosine) tetap menjadi inti sistem.

## Konsekuensi

- Setiap artefak terlatih harus bisa dibangun ulang dari repo ini dengan satu perintah training.
- Evaluasi wajib membandingkan IR-only vs classifier vs gabungan agar terlihat kontribusi masing-masing.
