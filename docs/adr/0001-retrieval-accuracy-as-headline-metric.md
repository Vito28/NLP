# 1. "95% mirip LLM" diukur sebagai Retrieval Accuracy, bukan kemiripan teks

Tanggal: 2026-12-02
Status: Diterima

## Konteks

Target proyek: chatbot tanpa model (NLP pipeline + Bag-of-Words + Information Retrieval) yang balasannya "95% mirip LLM" untuk pertanyaan sehari-hari.

Tanpa model, kemiripan *makna* tidak bisa diukur langsung. Metrik leksikal (cosine BoW, ROUGE-L, BLEU) terhadap jawaban LLM yang ditulis dengan kata-kata berbeda realistisnya hanya ~0.4–0.7, sehingga 95% tidak mungkin dicapai kecuali teksnya identik.

## Keputusan

- Setiap **Response** di Knowledge Base ditulis bergaya LLM. Jika Intent yang dipilih benar, balasannya *adalah* jawaban bergaya LLM.
- Metrik utama = **Retrieval Accuracy (Top-1)** pada Test Set berisi parafrase yang tidak ada di Knowledge Base (+ Out-of-Domain Query). Target ≥ 95%.
- **Answer Similarity** (cosine BoW, Jaccard, ROUGE-L, BLEU, dll.) terhadap Reference Answer yang ditulis terpisah tetap dilaporkan sebagai pembanding jujur, bukan klaim 95%.

## Konsekuensi

- Klaim "95% mirip LLM" berarti "95% Query dijawab dengan Intent yang benar", dan harus dinyatakan demikian di laporan.
- Test Set dan Knowledge Base wajib disjoint; tanpa itu Retrieval Accuracy tidak bermakna.
- Reference Answer sengaja ditulis berbeda dari Response, sehingga Answer Similarity akan jauh di bawah 95% — ini ekspektasi, bukan kegagalan.
