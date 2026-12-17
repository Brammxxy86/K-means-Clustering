"""
TA-09: Segmentasi Nasabah Kartu Kredit dengan K-Means Clustering
Nama : Bayu Muhammad Ramadhan | NIM : 301240008 | Kelas : 5A
"""
import base64
import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # grafik dibuat tanpa jendela GUI
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "CC GENERAL.csv"
K_OPTIMAL = 4
FITUR_UTAMA = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT",
               "PAYMENTS", "PURCHASES_FREQUENCY", "PRC_FULL_PAYMENT"]

# 1. Load data dan preprocessing
if not DATA_PATH.exists():
    raise SystemExit(f"Dataset belum ada. Letakkan file di: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["CUST_ID"])          # buang kolom identitas (noise)
X = X.fillna(X.median())                  # imputasi median
scaler = StandardScaler()                 # samakan skala semua fitur
X_scaled = scaler.fit_transform(X)

# 2. Elbow Method dan Silhouette Score (k = 1 sampai 10)
evaluasi = []
for k in range(1, 11):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    sil = silhouette_score(X_scaled, m.labels_) if k > 1 else None
    evaluasi.append({"k": k, "wcss": m.inertia_, "silhouette": sil})

# 3. Model final dan reduksi dimensi PCA
model = KMeans(n_clusters=K_OPTIMAL, n_init=10, random_state=42)
df["Cluster"] = model.fit_predict(X_scaled)
pca = PCA(n_components=2, random_state=42)
komponen = pca.fit_transform(X_scaled)

# 4. Cluster profiling dan nama julukan
profil = X.groupby(df["Cluster"]).mean()
jumlah = df["Cluster"].value_counts().sort_index()


def beri_nama(p):
    """Nama segmen ditentukan dari ciri paling menonjol tiap cluster."""
    nama, sisa = {}, list(p.index)
    vip = p.loc[sisa, "PURCHASES"].idxmax()
    nama[vip] = ("Big Spenders (VIP)",
                 "Tawarkan program reward premium dan layanan prioritas.")
    sisa.remove(vip)
    tunai = p.loc[sisa, "CASH_ADVANCE"].idxmax()
    nama[tunai] = ("Cash Advance Users",
                   "Tawarkan konversi tagihan ke cicilan berbunga ringan "
                   "dan pantau risiko gagal bayar.")
    sisa.remove(tunai)
    aktif = p.loc[sisa, "PURCHASES_FREQUENCY"].idxmax()
    nama[aktif] = ("Active Shoppers",
                   "Beri cashback cicilan dan bundling merchant (upselling).")
    sisa.remove(aktif)
    for c in sisa:
        nama[c] = ("Low Activity",
                   "Jalankan promo re-aktivasi dengan bonus transaksi pertama.")
    return nama


segmen = beri_nama(profil)


def ke_gambar(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def grafik_elbow():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ks = [e["k"] for e in evaluasi]
    ax[0].plot(ks, [e["wcss"] for e in evaluasi], marker="o")
    ax[0].axvline(K_OPTIMAL, ls="--", c="red")
    ax[0].set(title="Elbow Method", xlabel="k", ylabel="WCSS", xticks=ks)
    ax[1].plot(ks[1:], [e["silhouette"] for e in evaluasi[1:]], marker="o")
    ax[1].set(title="Silhouette Score", xlabel="k", xticks=ks[1:])
    return ke_gambar(fig)


def grafik_pca():
    fig, ax = plt.subplots(figsize=(8, 6))
    for c, (nama, _) in sorted(segmen.items()):
        t = komponen[df["Cluster"] == c]
        ax.scatter(t[:, 0], t[:, 1], s=8, alpha=.6, label=f"{c}: {nama}")
    ax.set(title="Visualisasi Cluster (PCA 2D)", xlabel="PC1", ylabel="PC2")
    ax.legend()
    return ke_gambar(fig)


def grafik_snake():
    norm = pd.DataFrame(X_scaled, columns=X.columns).groupby(df["Cluster"]).mean()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for c in norm.index:
        ax.plot(FITUR_UTAMA, norm.loc[c, FITUR_UTAMA], marker="o",
                label=f"{c}: {segmen[c][0]}")
    ax.axhline(0, c="gray", lw=.8)
    ax.set(title="Snake Plot (rata-rata terstandarisasi)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    return ke_gambar(fig)


GAMBAR = {"elbow": grafik_elbow(), "pca": grafik_pca(), "snake": grafik_snake()}

# 5. Aplikasi web
app = Flask(__name__)

HALAMAN = """
<!doctype html><html lang="id"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Segmentasi Nasabah</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1000px;margin:auto;padding:16px;color:#1d2433}
img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{border:1px solid #ccd;padding:6px;text-align:left}
.scroll{overflow-x:auto}input{width:130px}label{display:inline-block;margin:4px;font-size:12px}
.hasil{background:#e8f5e9;padding:12px;border-radius:8px}
</style>
<h1>Segmentasi Nasabah Kartu Kredit (K-Means)</h1>
<p>Bayu Muhammad Ramadhan - 301240008 - 5A | {{ n }} nasabah, K = {{ k }}</p>
<h2>Penentuan K</h2><img src="data:image/png;base64,{{ g.elbow }}">
<h2>Sebaran Cluster</h2><img src="data:image/png;base64,{{ g.pca }}">
<h2>Profil Cluster</h2><div class="scroll"><table>
<tr><th>Cluster</th><th>Segmen</th><th>Jumlah</th>
{% for f in fitur %}<th>{{ f }}</th>{% endfor %}<th>Strategi</th></tr>
{% for c in profil.index %}<tr><td>{{ c }}</td><td>{{ segmen[c][0] }}</td><td>{{ jumlah[c] }}</td>
{% for f in fitur %}<td>{{ "%.2f"|format(profil.loc[c, f]) }}</td>{% endfor %}
<td>{{ segmen[c][1] }}</td></tr>{% endfor %}</table></div>
<img src="data:image/png;base64,{{ g.snake }}">
<h2>Cek Segmen Nasabah Baru</h2>
{% if hasil is not none %}<p class="hasil"><b>Cluster {{ hasil }}: {{ segmen[hasil][0] }}</b><br>{{ segmen[hasil][1] }}</p>{% endif %}
{% if error %}<p style="color:red">{{ error }}</p>{% endif %}
<form method="post">{% for f, v in isian.items() %}
<label>{{ f }}<br><input type="number" step="any" min="0" name="{{ f }}" value="{{ v }}" required></label>{% endfor %}
<p><button>Prediksi Segmen</button></p></form></html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    isian = X.median().round(2).to_dict()
    hasil = error = None
    if request.method == "POST":
        try:
            isian = {f: float(request.form[f]) for f in X.columns}
            baru = scaler.transform(pd.DataFrame([isian]))
            hasil = int(model.predict(baru)[0])
        except (KeyError, ValueError):
            error = "Semua kolom wajib diisi dengan angka yang valid."
    return render_template_string(
        HALAMAN, n=len(df), k=K_OPTIMAL, g=GAMBAR, profil=profil,
        segmen=segmen, jumlah=jumlah, fitur=FITUR_UTAMA, isian=isian,
        hasil=hasil, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
