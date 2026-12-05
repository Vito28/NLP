# 3. Jawaban berlapis: Knowledge Base → Corpus → web → Fallback

Tanggal: 2026-12-05
Status: Diterima (menggantikan spec Q4 "tidak ada pemanggilan API" untuk pencarian; ADR 0002 tetap berlaku)

Knowledge Base tidak lagi menjadi satu-satunya sumber jawaban. Query yang tidak cocok dengan Intent mana pun dan tergolong **Factual Query** dicari di **Corpus** lokal (Wikipedia), lalu di web. Untuk saat ini "web" hanya Wikipedia Search API (ID/EN, tanpa key); search engine umum ber-key seperti Brave dapat ditambahkan kemudian. Hasil web tetap diperingkat ulang dengan TF-IDF + N-gram + cosine milik proyek dan dijawab secara ekstraktif, sehingga yang dipakai dari luar hanya *teks*, bukan model atau jawaban jadi. Obrolan ringan yang tidak cocok tetap mendapat Fallback Response dan tidak pernah dicari ke web, supaya "asdfgh" atau hinaan tidak menghasilkan potongan artikel acak.

## Konsekuensi

- Sistem bergantung pada layanan pencarian eksternal (jaringan, kuota, API key), dan jawaban web tidak deterministik, sehingga tidak bisa masuk Held-out Test Set secara stabil.
- Retrieval Accuracy (ADR 0001) tetap metrik utama untuk Knowledge Base; lapisan Corpus/web memerlukan metrik tersendiri.
