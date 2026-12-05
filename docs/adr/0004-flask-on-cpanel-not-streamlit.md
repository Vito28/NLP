# 4. UI tetap Flask di cPanel, bukan Streamlit

Tanggal: 2026-12-05
Status: Diterima

Aplikasi akan ditayangkan di shared hosting cPanel lewat "Setup Python App" (Passenger/WSGI). Streamlit sempat dipilih, lalu dibatalkan karena membutuhkan server WebSocket yang terus hidup, sesuatu yang umumnya tidak tersedia di shared hosting, dan karena Tailwind tidak bisa dipakai bebas di dalamnya (`st.html` tidak menjalankan script, `components.html` hanya mendandani iframe). Flask yang sudah ada cocok dengan WSGI dan membebaskan UI memakai Tailwind (CSS terkompilasi).

## Konsekuensi

- RAM dan CPU hosting terbatas: indeks TF-IDF, Corpus, dan Lexicon Graph dibangun offline lalu hanya dimuat (`.npz`/SQLite) saat start, tidak pernah dilatih di server.
- Riwayat sesi disimpan di SQLite di server, bukan di cookie Flask (batas 4 KB).
- Corpus tidak diperbarui saat menjawab: Passage web disimpan sebagai cache, lalu Cron Job cPanel tiap malam melakukan fit ulang TF-IDF dan menukar artefak secara atomik, karena IDF tidak bisa diperbarui per dokumen.
