# Spec — Everyday Chatbot (NLP + IR, tanpa model pretrained)

Tanggal: 2026-12-02 · Hasil sesi grilling Q1–Q28. Istilah mengikuti [GLOSSARY.md](../GLOSSARY.md). Keputusan besar: [ADR 0001](adr/0001-retrieval-accuracy-as-headline-metric.md), [ADR 0002](adr/0002-no-pretrained-models-self-trained-allowed.md).

## Tujuan

Chatbot percakapan sehari-hari (non-teknis) yang Reply-nya bergaya LLM, contoh:
`Hello how are you?` → `I'm doing well! Thanks for asking! 😊 How are you doing today?`
Target: **Retrieval Accuracy Top-1 ≥ 95%** pada Held-out Test Set.

## Keputusan

| # | Keputusan |
|---|---|
| Q1/Q10 | Dua bahasa: Inggris (`en`) & Indonesia (`id`). Intent yang sama untuk kedua bahasa. |
| Q2 | Metrik utama Retrieval Accuracy; Answer Similarity hanya pembanding (ADR 0001). |
| Q3/Q19 | ±1000 Intent: ±200 Intent inti ditulis manual + ±800 dari Intent Family (tiap entitas = Intent sendiri). Pattern sebanyak mungkin per bahasa. |
| Q4 | Test Set statis ditulis Claude; tidak ada pemanggilan LLM/API. |
| Q5/Q12/Q22 | Boleh library algoritmik (NLTK Snowball, Sastrawi, scikit-learn, rouge-score, sacrebleu, Flask) dan model klasik yang dilatih sendiri. Dilarang model/embedding pretrained (ADR 0002). |
| Q6 | UI web Flask + HTML/JS, menampilkan intent & skor di bawah tiap Reply. |
| Q7 | Fallback Response bila skor < threshold. |
| Q8 | Ablation: BoW binary / count / TF-IDF, ± stemming, ± stopword, ± normalisasi. |
| Q9 | Modul Python + `notebooks/evaluation.ipynb`. |
| Q11 | Deteksi bahasa berbasis aturan; satu index per bahasa; Query campuran → skor tertinggi dari kedua index; Reply dalam bahasa Query. |
| Q13 | Kamus slang/singkatan per bahasa (150–250 entri) + koreksi typo edit-distance (`difflib`). |
| Q14 | Emoji di Query dibuang, kecuali emoji sapaan dipetakan ke token (`emo_wave`, `emo_smile`, …). Emoji di Response dipertahankan. |
| Q15 | 2–3 varian Response/Acknowledgment/Follow-up; UI memilih acak, evaluasi selalu varian pertama. |
| Q16/Q25 | Test Set ±1.300 Query: Intent inti 2/bahasa (800), sampel 200 Intent Family 1/bahasa (400), Out-of-Domain 50/bahasa (100). Ditulis gaya manusia (typo, slang), bukan dari template KB. Disjoint dari KB. |
| Q17 | Retrieval: Top-1, Top-3, MRR, P/R/F1 deteksi Out-of-Domain, Intent paling sering tertukar. Similarity: cosine BoW, cosine TF-IDF, Jaccard, ROUGE-1, ROUGE-L, BLEU, chrF. Per bahasa + keseluruhan. |
| Q18/Q21 | Multi-giliran lewat Context: Intent dengan `context_set` mengaktifkan Context selama 2 giliran; Intent dengan `context_required` yang cocok mendapat boost +0.15 (di-tuning). |
| Q20 | Skema Intent: `id, intent, patterns, responses, acknowledgments, follow_up` (masing-masing `{en:[], id:[]}`), `context_set`, `context_required`. Reply = Response + Acknowledgment + Follow-up. |
| Q23 | Test Set dibagi stratified 50/50: Dev Set (boleh dipakai memperbaiki) & Held-out Test Set (hanya laporan akhir). |
| Q24 | Kandidat pencocokan: IR (BoW + **cosine similarity**, wajib ada), classifier (LR/NB), Hybrid α·cosine + (1−α)·p_clf. Pemenang di Dev Set dipakai UI; cosine similarity selalu bagian dari sistem. |
| Q26 | Dialog Test Set: 50 percakapan/bahasa, 2–4 giliran; metrik Context Accuracy, dengan & tanpa Context; split Dev/Held-out. |
| Q27 | Answer Similarity membandingkan Reply utuh (varian pertama) dengan Reference Answer. |
| Q28 | Struktur sesedikit mungkin file; dikerjakan bertahap, commit per tahap ke `main`. |
| Tambahan 1 | **Synonym Mapping**: `data/normalization.json → synonyms.{en,id}` berformat `{"kanonik": ["variasi", ...]}` (mis. `"hello": ["hi","hey","hiya"]`, `"how are you": ["how's it going", ...]`). Frasa variasi (boleh multi-kata) diganti ke bentuk kanonik pada Query **dan** Pattern; pencocokan frasa terpanjang lebih dulu. |
| Tambahan 2 | **Query Normalization** = slang/singkatan → pemadatan huruf berulang → koreksi typo → Synonym Mapping, diterapkan sama pada Query dan Pattern. |
| Tambahan 3 | Koreksi typo memakai **Character N-Gram** (trigram, untuk mencari kandidat) + **Levenshtein Distance** (untuk memilih kandidat), menggantikan `difflib`. |
| Tambahan 4 | **Kombinasi kata berurutan**: fitur BoW = unigram + bigram kata (`ngram_max = 2`), sehingga "not good" ≠ "good". Ablation membandingkan unigram saja vs unigram+bigram. |

## Pipeline NLP

`clean` (lowercase, hapus URL/angka-simbol, peta emoji sapaan, pemadatan huruf berulang "hiiii"→"hii") → `tokenize` → `normalize` (kamus slang, contraction, koreksi typo char-trigram + Levenshtein, Synonym Mapping) → `stopword removal` → `stemming` (Snowball EN / Sastrawi ID) → **representasi BoW** (unigram + bigram) → **cosine similarity** terhadap Pattern → skor per Intent (max cosine Pattern milik Intent).

Stopword list **dibuat sendiri dan minimal** (artikel/partikel seperti `the, a, an, please, dong, sih, deh`). Stopword list bawaan scikit-learn/Sastrawi membuang `how, are, you, apa, kabar`, sehingga "How are you?" menjadi kosong. Ablation tetap membandingkan dengan/tanpa stopword.

## Catatan perubahan

- Q16 awalnya menentukan threshold dengan *leave-one-out* pada Pattern KB. Setelah Q23 memperkenalkan Dev Set yang memang boleh dilihat, **threshold, α dan boost di-tuning pada Dev Set**: tidak ada kebocoran ke Held-out, dan leave-one-out pada classifier terlalu mahal (±12.000 retrain).

---

# Revisi 2 — Semantic, Corpus, web, UI (2026-12-05)

Hasil sesi grilling Q1–Q41. Istilah baru di [GLOSSARY.md](../GLOSSARY.md): Corpus, Passage, Answer Source, Lexicon Graph, Concept, Surface Form, Register, Opener, Factual Query, Lexical Query, Match Score. Keputusan besar: [ADR 0003](adr/0003-layered-answer-sources-with-web-search.md) (jawaban berlapis + web), [ADR 0004](adr/0004-flask-on-cpanel-not-streamlit.md) (Flask di cPanel). ADR 0001 & 0002 tetap berlaku.

## Menggantikan keputusan lama

| Lama | Baru |
|---|---|
| Q4 tidak ada pemanggilan API | Wikipedia Search API boleh, hanya untuk Factual Query (ADR 0003) |
| Q8/params: representasi hasil tuning (`binary`) | TF-IDF dikunci; binary/count hanya ablation (Q6) |
| Q13 + Tambahan 1: kamus `slang`/`synonyms` datar | Diturunkan dari Lexicon Graph (Q2) |
| Q6: Flask UI sederhana | Flask + Tailwind bergaya aplikasi chat modern (Q33–Q37); Streamlit ditolak (ADR 0004) |
| Fallback untuk semua Query tak cocok | Fallback hanya bila semua Answer Source gagal / Query bukan faktual |

## Arsitektur

```
UI (Flask + Tailwind)
 → Query Processing: clean → tokenize → normalisasi (Lexicon Graph: slang, singkatan, typo) → lepas Opener
   → Synonym Mapping → Query Expansion (Concept + tetangga 1 lompatan) → stopword → stemming
 → Lexical Engine: TF-IDF word 1–2 + char 3–5 (KB) + cosine
 → Symbolic Semantic Engine: cosine himpunan Concept (Lexicon Graph / WordNet) + negasi via antonim
 → Retrieval & Ranking KB: w1·cos_lex + w2·cos_concept + w3·p_clf (+ boost Context) ≥ τ_KB ?
     ya → jawaban KB
     tidak + Factual Query → Corpus (TF-IDF word 1–2, Passage → kalimat) ≥ τ_Corpus ?
       tidak → Wikipedia live → ekstraksi teks → Passage → kalimat
       tidak ada hasil → Fallback Response
     tidak + bukan faktual → Fallback Response
 → Dialogue Management: Context, Conversation State (nama, topik terakhir, Register, 10 giliran)
 → Response Composition: Opener + Response/kalimat ekstraktif + Acknowledgment + Follow-up
 → Reply + Answer Source + Match Score + Sumber
```

## Keputusan

| # | Keputusan |
|---|---|
| Q1/Q18 | Pengolahan bahasa = normalisasi **dan** Lexical Query; keduanya dari satu Lexicon Graph. Family `word_meaning` (arti slang/singkatan, contoh kalimat wajib). |
| Q2/Q17/Q22 | **Lexicon Graph**: Concept (synset WordNet/OMW bila ada, buatan sendiri untuk slang) ↔ Surface Form (`lang`, `register`, `example`). Edge: `expresses`, `abbreviation_of`, `slang_of`, `translation_of`, `synonym`, `antonym`, `hypernym`, `hyponym`, `meronym`, `related_to`. Concept mencakup kata isi Pattern KB, lintas bahasa. |
| Q3 | Semantic tanpa model jadi: ekspansi Concept + (opsional) LSA yang dilatih sendiri. Bobot ekspansi awal: sinonim 1.0, hiper/hiponim 0.5, meronim 0.3, `related_to` 0.5; antonim tidak untuk ekspansi. Di-tuning di Dev Set. |
| Q22 | Ambiguitas makna: hanya synset yang lemanya ada di KB/Corpus, dipilih dengan Lesk sederhana. |
| Q23 | Negasi + kata sifat ber-antonim → Concept antonim ("gak senang" → SAD). |
| Q4/Q10 | Web hanya untuk Factual Query (aturan: kata tanya + kata isi tak dikenal KB). Untuk sekarang hanya Wikipedia Search API; Brave dsb. nanti lewat konfigurasi. |
| Q5/Q24/Q29 | KB = obrolan; Corpus = Passage Wikipedia + KBBI + cache web. Prioritas "apa itu X": `what_is` KB → `word_meaning` → KBBI → Wikipedia. KBBI juga dipakai sebagai daftar lema untuk koreksi typo & deteksi bahasa. File di `data/raw/kbbi.sql` (tidak di-commit); build jalan tanpanya bila tidak ada. |
| Q6/Q41 | KB: TF-IDF word 1–2 + char_wb 3–5. Corpus: TF-IDF word 1–2. |
| Q7 | Opener dilepas dari Query dan dipantulkan di awal Reply ("Hai! 👋 …"); tidak ada multi-intent penuh. |
| Q8 | Intent emosional: empati + tips dari KB + Follow-up penawaran; persetujuan pengguna memicu `search_query` milik Intent ke Corpus/web. |
| Q9/Q31/Q39 | Corpus = paragraf pembuka ±10 ribu artikel per bahasa (Vital Articles EN + terpopuler 12 bulan idwiki/enwiki), diunduh lewat API saat build. `--max-articles` sebagai parameter. |
| Q11 | Cari dulu di bahasa Query, lalu bahasa lain; bila jawaban beda bahasa, Reply memberi tahu. Concept lintas bahasa dipakai sebagai kata kunci. |
| Q12 | Jawaban ekstraktif maks. 2 kalimat, ditulis langsung ("Soekarno adalah …") tanpa "Menurut Wikipedia"; sumber hanya lewat tombol Sumber. |
| Q13/Q21 | Conversation State: nama (regex "nama saya/aku X", "panggil aku X", "my name is X", "call me X"; bukan "I'm X"; cadangan lewat Context setelah bot bertanya nama), topik terakhir (kata ganti pada Factual Query diganti topik terakhir), Register, 10 giliran terakhir. Response boleh memakai slot `{user_name}`. Disimpan di SQLite server. |
| Q14 | Register Query dideteksi dari Lexicon Graph; Reply memilih varian Response santai/formal. Varian ditulis untuk Intent inti dulu. |
| Q16/Q32 | Retrieval Accuracy KB tetap metrik utama. Tambahan: Routing Accuracy (`expected_source` di Test Set; OOD faktual dilabeli ulang), Factual Test Set ±100 Query/bahasa dengan `gold_passage` (MRR@5, Top-1 kalimat), split 50/50 Dev/Held-out. Web dan cache web tidak masuk angka utama. |
| Q20 | Setiap Reply menampilkan Answer Source + **Match Score** (%) + rincian leksikal/semantik. |
| Q25 | Family `word_relation`: sinonim, antonim, hiponim ("contoh jenis"), meronim ("bagian dari"), hipernim ("termasuk apa"), EN & ID, maks. 4 contoh. |
| Q26/Q38 | Artefak build: `data/lexicon_seed.json` (tulisan tangan) + WordNet/OMW (+ KBBI) → `data/lexicon.db`; `corpus_build.py` → `data/corpus/passages.sqlite`, `vectorizer_{id,en}.joblib`, `matrix_{id,en}.npz`. Server hanya memuat, tidak pernah fit. |
| Q27 | Routing seperti diagram; w dan τ di-tuning di Dev Set. |
| Q40 | Passage live disimpan sebagai cache; Cron Job cPanel tiap malam `corpus_build.py --refresh` → fit ulang, tukar artefak atomik; aplikasi memuat ulang bila file berubah. |
| Q19 | Deploy: cPanel "Setup Python App" (Passenger/WSGI), Flask. |
| Q33 | Tata letak: sidebar kiri yang bisa diciutkan (Obrolan baru + daftar obrolan; off-canvas di HP), kolom tengah `max-w-3xl`, pesan pengguna gelembung abu kanan, Reply tanpa gelembung + avatar, kotak ketik melayang membulat (Enter kirim, Shift+Enter baris baru), layar kosong dengan sapaan + 4 kartu saran. Identitas Vito sendiri, tanpa aset merek lain. |
| Q34 | Daftar obrolan di `localStorage`, isi + Conversation State di SQLite dengan ID acak; hapus per obrolan; data server dibersihkan setelah 30 hari; tanpa login. |
| Q35 | Baris aksi per Reply: ikon Answer Source · Match Score · Salin · Sumber. Sumber membuka panel kanan: judul + tautan/nama Intent, Passage dengan kalimat terpakai disorot, rincian skor, Top-3 kandidat. Tanpa 👍/👎 dan jawab ulang di MVP. |
| Q36 | Indikator mengetik selama proses, efek ketik sisi browser, markdown sederhana dengan HTML di-escape. |
| Q37 | Tema terang/gelap ikut sistem + tombol pengalih; font Inter/system; label UI berbahasa Indonesia, Reply mengikuti bahasa Query. Tailwind via CSS terkompilasi. |

## Urutan pengerjaan MVP (Q28)

1. Lexicon Graph (seed JSON + WordNet/OMW [+ KBBI] → SQLite), migrasi `slang`/`synonyms`
2. TF-IDF dikunci + Symbolic Semantic Engine + skor gabungan
3. Opener + Conversation State (nama, topik, Register, riwayat SQLite)
4. Family `word_meaning` + `word_relation`
5. Corpus Wikipedia (+ KBBI) offline + pencarian Passage → kalimat
6. Wikipedia live search + cache + refresh Cron
7. UI Tailwind bergaya aplikasi chat + badge Answer Source/Match Score + panel Sumber
8. Evaluasi: Retrieval Accuracy, Routing Accuracy, Factual Test Set, ablation

Setiap tahap selesai dengan tes hijau sebelum lanjut.

## Catatan perubahan Revisi 2 (implementasi)

- **Lexical Query diparse, bukan Intent Family.** Spec menyebut Family `word_meaning`/`word_relation`. Implementasinya parser pola (`lexical.py`: "artinya X", "sinonim X", "kalau X?") yang menjawab langsung dari Lexicon Graph. Alasannya, setiap kata di Lexicon akan menjadi ribuan Pattern KB yang mendominasi pencocokan.
- **`data/params.json` bertingkat**, yaitu `{"kb": {...}, "router": {"corpus_threshold", "kb_trust"}}`. Bagian `kb` untuk Chatbot, bagian `router` untuk Vito.
- **Factual Query** = kata tanya + ≥ 1 kata isi (tanpa kata tanya dan filler) (setelah normalisasi dan stemming) yang tidak dikenal KB. Bila KB sudah cocok dengan skor ≥ `kb_trust` (0.4), rute faktual hanya menang kalau lebih dari separuh kata isinya asing bagi KB.
- **Topik Corpus mengalahkan Intent yang tak berkaitan.** Pertanyaan yang memuat utuh judul Passage teratas (skor ≥ `corpus_threshold`) dijawab dari Corpus bila: tidak ada Intent yang cocok; Intent yang cocok tidak membahas judul itu ("where do tigers live" → bukan `bot_location`), dengan syarat tambahan untuk Intent definisi `what_is_*` bahwa judul mencakup lebih banyak kata Query daripada Intent-nya; atau pertanyaan siapa/kapan/mengapa/bagaimana tentang topik `what_is_*`. Tanpa Passage di atas ambang, jawaban KB tetap dipakai, sehingga obrolan tidak pernah dilempar ke web.
- **Koreksi typo tidak mengubah kata nyata.** Form Lexicon Graph dalam bahasa Query, kata judul Corpus, dan bentuk tunggal EN keduanya dibiarkan ("darah" tidak lagi menjadi "marah", "paris" tidak menjadi "park").
- **Pencarian Corpus memakai judul.** Skor Passage = (cosine teks word 1–2 + cosine char_wb 3–5 kata isi Query terhadap judul) / 2, hanya untuk Passage yang teksnya sudah cocok. Indeks judul dibangun dari `passages.sqlite` saat dimuat, sehingga tidak perlu build ulang.
- **Routing Accuracy** menyatukan Corpus/KBBI/web sebagai satu rute "faktual". Mana yang menjawab bergantung pada isi Corpus saat itu, bukan pada keputusan routing. Factual Top-1 mengukur Corpus-nya.
- **Build Corpus tahan rate limit**: 429 dari Wikipedia membuat jeda adaptif, dan unduhan di-checkpoint di `data/raw/corpus_cache/` sehingga bisa dilanjutkan.
