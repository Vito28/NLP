# Everyday Chatbot (NLP + IR, tanpa model)

Chatbot percakapan sehari-hari dua bahasa (Inggris & Indonesia) yang menjawab dengan cara *mencari* jawaban bergaya LLM di sebuah **Knowledge Base**, bukan dengan model bahasa.

## Language

### Knowledge Base

**Knowledge Base**:
Kumpulan seluruh **Intent** beserta **Pattern** dan **Response**-nya; satu-satunya sumber jawaban chatbot.
_Avoid_: dataset, corpus, glossary, vocabulary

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
Jawaban sopan yang meminta pengguna mengulang/merumuskan ulang, diberikan ketika tidak ada **Intent** yang cukup mirip.
_Avoid_: default answer, error message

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
