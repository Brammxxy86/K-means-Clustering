# Segmentasi Nasabah Kartu Kredit (K-Means)
TA-09 Pembelajaran Mesin - Bayu Muhammad Ramadhan (301240008), Kelas 5A

## Dataset
Unduh `CC GENERAL.csv` dari https://www.kaggle.com/datasets/arjunbhasin2013/ccdata lalu letakkan di folder `data/`.

## Menjalankan di localhost
```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Buka http://localhost:5000 (proses awal bisa memakan waktu karena model dilatih saat aplikasi mulai).

## Deploy ke Railway (opsional, sudah disiapkan)
1. Push repositori ke GitHub, termasuk folder `data/`.
2. Di Railway pilih New Project, Deploy from GitHub repo.
3. Buat domain di menu Settings, Networking.
