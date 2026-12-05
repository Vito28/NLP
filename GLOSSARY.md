# Everyday Chatbot (NLP + IR, tanpa model pretrained)

Chatbot dua bahasa (Inggris & Indonesia) yang menjawab dengan cara *mencari*: obrolan sehari-hari dari **Knowledge Base**, pertanyaan faktual dari **Corpus** lalu web, tanpa model bahasa pretrained.

## Language

### Knowledge Base

**Knowledge Base**:
Kumpulan seluruh **Intent** beserta **Pattern** dan **Response**-nya; **Answer Source** pertama, untuk obrolan sehari-hari.
_Avoid_: dataset, corpus, glossary, vocabulary

**Corpus**:
Kumpulan dokumen faktual lokal (artikel Wikipedia, entri kamus KBBI, dan halaman web yang pernah diambil) yang dipecah menjadi **Passage**; **Answer Source** kedua, untuk **Factual Query**.
_Avoid_: knowledge base, dataset, dokumen

**Passage**:
Potongan pendek teks dari **Corpus** atau halaman web yang menjadi satuan pencarian dan bahan jawaban ekstraktif.
_Avoid_: chunk, paragraph, snippet

**Answer Source**:
Asal jawaban sebuah **Reply**, dicoba berurutan: **Knowledge Base**, **Lexicon Graph** (untuk **Lexical Query**), **Corpus**, web, lalu **Fallback Response**.
_Avoid_: tier, layer, backend

**Intent**:
Satu topik percakapan sehari-hari (mis. menanyakan kabar) yang dijawab dengan satu makna yang sama, apa pun cara pengguna bertanya.
_Avoid_: kategori, label, topic, class

**Pattern**:
Satu contoh variasi pertanyaan pengguna milik sebuah **Intent**, dalam satu bahasa.
_Avoid_: sample, question variant, utterance

**Intent Family**:
Sekelompok **Intent** yang dibangkitkan dari satu pola yang sama dengan entitas berbeda (mis. "Do you like pizza?" dan "Do you like sushi?" adalah dua **Intent** dalam satu keluarga).
_Avoid_: template intent, slot intent

**Response**:
Inti jawaban bergaya LLM milik sebuah **Intent**, dalam satu bahasa (mis. "I'm doing well!").
_Avoid_: answer, balasan

**Acknowledgment**:
Ungkapan sopan opsional yang menyertai **Response** (mis. "Thanks for asking!").
_Avoid_: thanks, courtesy

**Follow-up**:
Pertanyaan balik opsional dari chatbot di akhir **Reply** untuk melanjutkan percakapan (mis. "How about you?").
_Avoid_: question back, next question

**Reply**:
Pesan utuh yang dikirim chatbot dalam satu giliran: **Response**, lalu **Acknowledgment** dan **Follow-up** bila ada.
_Avoid_: output, message, jawaban bot

**Fallback Response**:
Jawaban sopan yang meminta pengguna mengulang/merumuskan ulang, diberikan ketika tidak ada **Answer Source** lain yang menghasilkan jawaban.
_Avoid_: default answer, error message

### Lexicon

**Lexicon Graph**:
Graf yang menghubungkan setiap **Surface Form** ke **Concept**-nya beserta relasi antarbentuk (singkatan, slang, terjemahan); satu-satunya sumber pemetaan kata di chatbot.
_Avoid_: kamus slang, synonym list, knowledge graph (tanpa keterangan)

**Concept**:
Satu makna yang tidak bergantung bahasa maupun cara penulisan (mis. sapaan, "ngomong-ngomong", negasi).
_Avoid_: meaning, sense, entity

**Surface Form**:
Satu cara menulis sebuah **Concept** dalam satu bahasa dan satu **Register** (mis. "btw", "by the way", "ngomong-ngomong").
_Avoid_: word, token, variant, alias

**Register**:
Ragam bahasa sebuah **Surface Form** atau **Query**: formal, santai, slang, atau singkatan.
_Avoid_: style, tone, gaya bahasa

**Opener**:
**Concept** basa-basi di awal **Query** (sapaan, terima kasih, "btw") yang dipisahkan dari maksud utama lalu dipantulkan di awal **Reply**.
_Avoid_: prefix, greeting intent, secondary intent

### Conversation

**Context**:
Penanda situasi percakapan yang diaktifkan oleh **Follow-up** dan berlaku beberapa giliran, sehingga **Intent** yang menjawab **Follow-up** itu lebih diutamakan.
_Avoid_: state, memory, session

**Session**:
Satu rangkaian percakapan seorang pengguna dengan chatbot, tempat **Context** disimpan.
_Avoid_: conversation, chat, user

### Evaluation

**Test Set**:
Kumpulan **Query** uji yang tidak ada di **Knowledge Base**, masing-masing dengan **Intent** yang benar (atau ditandai **Out-of-Domain**) dan **Reference Answer**.
_Avoid_: ground truth, eval data

**Dev Set**:
Bagian **Test Set** yang boleh dilihat dan dipakai untuk memperbaiki **Knowledge Base** maupun pipeline.
_Avoid_: validation set, training set

**Held-out Test Set**:
Bagian **Test Set** yang tidak pernah dilihat selama perbaikan; satu-satunya dasar klaim **Retrieval Accuracy** akhir.
_Avoid_: final test, blind set

**Query**:
Kalimat yang diketik pengguna (atau diambil dari **Test Set**) untuk dijawab chatbot.
_Avoid_: input, prompt, pertanyaan

**Factual Query**:
**Query** yang menanyakan fakta tentang dunia (siapa/apa/kapan/di mana), bukan obrolan; hanya jenis ini yang boleh dicari di **Corpus** dan web.
_Avoid_: knowledge question, pertanyaan umum

**Lexical Query**:
**Query** yang menanyakan arti sebuah **Surface Form** atau relasinya (sinonim, antonim, jenis, bagian, golongan); dijawab dari **Lexicon Graph**.
_Avoid_: word question, kamus query

**Match Score**:
Persentase kemiripan antara **Query** dan **Pattern** atau **Passage** yang dipilih, ditampilkan di bawah **Reply**; bukan peluang jawaban benar.
_Avoid_: accuracy, confidence, akurasi

**Reference Answer**:
Jawaban yang dianggap "jawaban LLM" untuk sebuah **Query** di **Test Set**, ditulis dengan kata-kata berbeda dari **Response** di **Knowledge Base**.
_Avoid_: gold answer, LLM output, target

**Out-of-Domain Query**:
**Query** yang tidak dimiliki oleh **Intent** mana pun, sehingga jawaban yang benar adalah **Fallback Response**.
_Avoid_: OOD, unknown, noise

**Retrieval Accuracy**:
Persentase **Query** di **Test Set** yang dijawab dengan **Intent** yang benar (termasuk **Fallback Response** untuk **Out-of-Domain Query**); metrik utama target 95%.
_Avoid_: akurasi, kemiripan 95%, similarity score

**Answer Similarity**:
Ukuran kemiripan leksikal antara jawaban chatbot dan **Reference Answer**; metrik pembanding, bukan metrik utama.
_Avoid_: semantic similarity, kemiripan semantik
