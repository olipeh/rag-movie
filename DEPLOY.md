# Demo online gratis di Render, lalu tempel di WordPress

## 1. Siapkan kunci Gemini khusus demo

1. Buka https://aistudio.google.com/apikey dan buat kunci di **project baru**. Kuota dihitung per project, jadi demo tidak menghabiskan kuota yang Anda pakai untuk latihan deepeval.
2. Jangan aktifkan billing di project itu. Kalau kuota gratis habis, demo hanya menolak pertanyaan sementara, dan tidak ada tagihan.
3. Jangan tulis kunci di file mana pun di repo ini, karena repo ini publik.

## 2. Deploy

1. Buka https://render.com/deploy?repo=https://github.com/olipeh/rag-movie dan masuk atau daftar.
2. Isi `GOOGLE_API_KEY` dengan kunci tadi saat diminta.
3. Pastikan plan yang tertulis **Free**, lalu jalankan deploy dan tunggu sampai statusnya **Live**.
4. Buka alamat `https://….onrender.com` yang muncul di halaman service, lalu coba satu pertanyaan.

Render kadang meminta kartu untuk verifikasi, walaupun plan-nya gratis. Kalau diminta di tautan tadi, coba buat manual dulu: **+ New → Web Service**, pilih repo ini, plan **Free**, lalu isi:

| Kolom | Isi |
|---|---|
| Build Command | `pip install -r requirements-web.txt` |
| Start Command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Environment | `PYTHON_VERSION` = `3.12.8` dan `GOOGLE_API_KEY` = kunci Anda |

## 3. Tempel di WordPress

Di editor halaman, tambahkan blok **Custom HTML**, lalu tempel kode ini. Ganti kedua `NAMA-ANDA` dengan alamat dari Render.

```html
<p>Demo ini memakai server gratis. Kalau baru dibuka, tunggu sekitar 1 menit.
<a href="https://NAMA-ANDA.onrender.com" target="_blank" rel="noopener">Buka di tab baru</a></p>
<iframe src="https://NAMA-ANDA.onrender.com" title="Demo RAG Movie Q&amp;A"
        width="100%" height="650" loading="lazy" style="border:1px solid #ddd;border-radius:8px"></iframe>
```

Kalau iframe hilang setelah disimpan, akun atau paket WordPress Anda tidak mengizinkannya. Pakai tautannya saja.

## Batasan versi gratis

- Server tidur setelah 15 menit tanpa pengunjung, dan perlu sekitar 1 menit untuk bangun.
- Catatan jawaban (SQLite) **terhapus** setiap kali server tidur atau deploy ulang. Untuk latihan database dan deepeval, siswa sebaiknya memakai Codespaces atau komputer sendiri (lihat README).
- Semua pengunjung berbagi satu kuota Gemini gratis. Kalau habis, muncul pesan "quota is used up". Kuota harian direset tengah malam waktu Pasifik.
- Pada paket gratis, Google dapat memakai pertanyaan untuk mengembangkan produknya. Ingatkan siswa agar tidak menulis data pribadi.
