# MarketMochi — Smart Retail Intelligence

## Menjalankan secara lokal (Windows)
1. Ekstrak folder project.
2. Buka folder `MarketMochi` di VS Code.
3. Buka Terminal dan jalankan:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Browser akan membuka aplikasi Streamlit.

## Struktur
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: dependensi.
- `MarketMochi_Export/`: file CSV, NPZ, JOBLIB, dan metadata hasil notebook.

## Catatan integritas analisis
Dashboard membaca file hasil export notebook. Aplikasi tidak melatih ulang K-Means atau Apriori.
Rekomendasi interaktif menggunakan transaksi training, label cluster, association rules, item index,
customer-item sparse matrices, cosine similarity, dan bobot alpha hasil validation yang diekspor.
Evaluasi testing ditampilkan dari file hasil notebook.

Pastikan seluruh isi folder `MarketMochi_Export` tetap berada di samping `app.py`.
