"""Dashboard segmentasi nasabah kartu kredit (Final Project Data Mining dan Visualisasi)."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Segmentasi Kartu Kredit", page_icon="💳", layout="wide")

# Data dibaca otomatis. File lokal dipakai bila ada, selain itu salinan publik (commit tetap).
DATA_URL = ("https://raw.githubusercontent.com/CSML1000-Winter2021-GroupA/credit-card-clustering/"
            "5d053bbe5dd900c18bf4e5ae0c90c75ca9efead9/data/CC%20GENERAL.csv")

# ---------------------------------------------------------------- tema hitam & silver
BG, PLAT, SILVER, STEEL, INK, ACCENT = "#08090B", "#121419", "#C8CDD5", "#8F96A3", "#E8EBF0", "#D4D8E0"
PANEL, GRID = "#101217", "#232730"
DIVERGING = [[0, "#5B94E5"], [0.5, "#1A1D24"], [1, "#D6655E"]]

FITUR_TURUNAN = ["CREDIT_UTIL", "PAYMENT_RATIO", "CASH_SHARE", "INST_SHARE", "AVG_TICKET"]
FITUR_FINAL = ["BALANCE", "BALANCE_FREQUENCY", "CREDIT_LIMIT", "PURCHASES_FREQUENCY",
               "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"] + FITUR_TURUNAN
KOLOM_PROFIL = ["BALANCE", "PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
                "CASH_ADVANCE_FREQUENCY", "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT", "CREDIT_UTIL",
                "PAYMENT_RATIO", "CASH_SHARE", "INST_SHARE"]

SEGMEN = {
    "Revolver Pembelian": dict(
        warna="#6EA8FE", ciri="Sering berbelanja dengan saldo besar dan jarang melunasi penuh.",
        aksi="Tawarkan konversi saldo ke cicilan dan pantau rasio pembayaran agar tidak menjadi gagal bayar."),
    "Pengguna Cash Advance": dict(
        warna="#E06C94", ciri="Tidak berbelanja, menarik tunai, utilisasi tinggi.",
        aksi="Pemantauan risiko ketat, tawarkan pembiayaan berbunga lebih rendah, dorong pemakaian untuk belanja."),
    "Transactor (Pelunas Tagihan)": dict(
        warna="#3AD2B8", ciri="Paling sering berbelanja, banyak cicilan, saldo kecil.",
        aksi="Pertahankan dengan reward dan cicilan 0%, pertimbangkan kenaikan limit terukur."),
    "Pengguna Pasif": dict(
        warna="#E5B24C", ciri="Saldo hampir tidak bergerak dan belanja jarang.",
        aksi="Program aktivasi: cashback transaksi pertama dan promo merchant."),
}

# Interpretasi dari notebook
TEKS = {
    "rumusan": "**Pertanyaan:** Nasabah kartu kredit seperti apa yang terbentuk dari perilaku penggunaan kartunya, dan bagaimana karakteristik tiap kelompok?\n\n**Tujuan:**\n1. Mengelompokkan 8.950 nasabah kartu kredit berdasarkan perilaku penggunaan kartu.\n2. Menentukan jumlah klaster dengan elbow, silhouette, dan dendrogram, lalu menilai metode mana (K-Means atau Hierarchical Ward) yang lebih baik.\n3. Menjelaskan karakteristik tiap segmen.\n4. Memberi rekomendasi strategi untuk tiap segmen.",
    "missing": "Tidak ada baris duplikat maupun `CUST_ID` ganda. Missing value hanya muncul pada dua variabel, yaitu `MINIMUM_PAYMENTS` (313 baris; 3,50%) dan `CREDIT_LIMIT` (1 baris; 0,01%). Pada nasabah yang `MINIMUM_PAYMENTS`-nya kosong, 76,7% memiliki `PAYMENTS` = 0, sehingga kekosongan ini kemungkinan berkaitan dengan tidak adanya pembayaran pada periode tersebut, bukan kesalahan acak. Karena distribusinya sangat miring, nilai kosong diisi dengan median.",
    "imputasi": "Setelah imputasi median, tidak ada missing value tersisa dan seluruh 8.950 baris dipertahankan. Ditemukan 8 baris dengan `CASH_ADVANCE_FREQUENCY` di atas 1 padahal variabel ini berupa proporsi (0 sampai 1), sehingga nilainya dibatasi maksimal 1. `MINIMUM_PAYMENTS` tetap diisi agar dataset bersih lengkap, tetapi tidak dipakai sebagai fitur clustering karena informasi pembayaran sudah diwakili `PAYMENT_RATIO` dan `PRC_FULL_PAYMENT`.",
    "outlier": "Berdasarkan aturan IQR, outlier terbanyak ada pada `CASH_ADVANCE` (1.030 nasabah; 11,51%), diikuti `PURCHASES` dan `PAYMENTS` (masing-masing 808; 9,03%) serta `BALANCE` (695; 7,77%). Boxplot memperlihatkan bahwa transformasi `log1p` menarik ekor kanan sehingga sebaran jauh lebih simetris. Outlier tidak dihapus karena mewakili nasabah dengan transaksi sangat besar yang justru penting untuk segmentasi. Untuk mengurangi pengaruh nilai ekstrem, fitur ditransformasi dengan `log1p` lalu distandarisasi sebelum clustering.",
    "deskriptif": "Rata-rata jauh di atas median pada variabel nominal: `BALANCE` (1.564,47 vs 873,39), `PURCHASES` (1.003,20 vs 361,28), `PAYMENTS` (1.733,14 vs 856,90), dan `CREDIT_LIMIT` (4.494,28 vs 3.000,00). Skewness positif tinggi (2,39 sampai 8,14; `MINIMUM_PAYMENTS` bahkan 13,85) menandakan sebagian kecil nasabah bertransaksi sangat besar. `CASH_ADVANCE` memiliki median 0 meski rata-ratanya 978,87, artinya lebih dari separuh nasabah tidak menarik tunai. `PRC_FULL_PAYMENT` juga bermedian 0,00 (rata-rata 0,15), sehingga mayoritas nasabah jarang melunasi tagihan secara penuh.",
    "distribusi": "`BALANCE`, `PURCHASES`, `CASH_ADVANCE`, dan `PAYMENTS` menceng ke kanan: frekuensi menumpuk di dekat nol dengan ekor panjang, dan garis median berada jauh di kiri rata-rata. `CREDIT_LIMIT` lebih moderat (skewness 1,52). `PRC_FULL_PAYMENT` menumpuk di nilai 0. Pola ini menjadi alasan dilakukannya transformasi `log1p`, karena clustering berbasis jarak akan didominasi nilai ekstrem jika data dipakai apa adanya.",
    "korelasi": "Heatmap pada data `log1p` memperlihatkan beberapa pasangan variabel yang berkorelasi sangat tinggi: `CASH_ADVANCE_FREQUENCY` dengan `CASH_ADVANCE_TRX` (0,94), `PURCHASES_FREQUENCY` dengan `PURCHASES_TRX` (0,92), `INSTALLMENTS_PURCHASES` dengan `PURCHASES_INSTALLMENTS_FREQUENCY` (0,91), `CASH_ADVANCE` dengan `CASH_ADVANCE_TRX` (0,90), dan `PURCHASES` dengan `PURCHASES_TRX` (0,89). Artinya nominal, frekuensi, dan jumlah transaksi sebenarnya mengukur hal yang hampir sama, sehingga perlu seleksi fitur agar satu aspek perilaku tidak dihitung berulang kali.",
    "pola": "Sebanyak 51,7% nasabah hanya berbelanja (4.627), 25,5% berbelanja sekaligus menarik tunai (2.279), dan 22,8% hanya menarik tunai tanpa belanja sama sekali (2.043). Hanya 1 nasabah yang tidak melakukan keduanya. Dengan demikian 48,3% nasabah pernah menggunakan cash advance, dan hampir seperempat nasabah memakai kartu kredit murni sebagai sarana tarik tunai. Pola dasar ini sudah mengisyaratkan adanya kelompok pembelanja dan kelompok penarik tunai yang berbeda.",
    "turunan": "Lima fitur rasio mengukur perilaku secara relatif, bukan nominal. `CREDIT_UTIL` rata-rata 0,39 (median 0,30) dan maksimum 15,91, nilai di atas 1 berarti saldo melebihi limit. `PAYMENT_RATIO` bermedian 1,40 tetapi maksimum 14.229,88, sangat miring karena saldo nasabah tertentu hampir nol. `CASH_SHARE` bermedian 0 namun kuartil ketiganya 0,95, artinya nasabah cenderung berada di dua kutub: tidak memakai cash advance sama sekali atau sangat mengandalkannya. `INST_SHARE` bermedian 0,18 dengan kuartil ketiga 1,00, menunjukkan sebagian nasabah hampir seluruh belanjanya lewat cicilan.",
    "seleksi": "Terdapat 6 pasangan fitur dengan korelasi di atas 0,85, yang bersumber dari tiga variabel: `CASH_ADVANCE_TRX`, `PURCHASES_TRX`, dan `PURCHASES_INSTALLMENTS_FREQUENCY`. `TENURE` bernilai 12 pada 84,7% nasabah sehingga hampir konstan dan tidak membedakan nasabah. Fitur final berjumlah 11: frekuensi (`BALANCE_FREQUENCY`, `PURCHASES_FREQUENCY`, `CASH_ADVANCE_FREQUENCY`), `PRC_FULL_PAYMENT`, `BALANCE`, `CREDIT_LIMIT`, dan lima fitur rasio. Variabel nominal (`PURCHASES`, `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`, `CASH_ADVANCE`, `PAYMENTS`, `MINIMUM_PAYMENTS`) tidak dimasukkan langsung karena sudah diwakili rasio, sehingga tidak ada aspek perilaku yang terhitung ganda.",
    "transformasi": "`log1p` menurunkan skewness fitur yang sangat miring: `CREDIT_UTIL` dari 7,42 menjadi 0,39, `PAYMENT_RATIO` dari 46,94 menjadi 1,40, `AVG_TICKET` dari 11,50 menjadi -0,68, `BALANCE` dari 2,39 menjadi -0,86, dan `CREDIT_LIMIT` dari 1,52 menjadi -0,10. Transformasi ini kurang membantu fitur yang menumpuk di batas, yaitu `BALANCE_FREQUENCY` (-2,02 menjadi -2,29), `PRC_FULL_PAYMENT` (1,94 menjadi 1,75), dan `CASH_ADVANCE_FREQUENCY` (1,79 menjadi 1,44). Setelah standardisasi, setiap fitur memiliki rata-rata 0 dan standar deviasi 1 sehingga bobotnya setara dalam perhitungan jarak.",
    "pca": "PC1 menjelaskan 40,2% varians dan PC2 19,3%, sehingga dua komponen pertama mencakup 59,5%. Dibutuhkan 5 komponen untuk mencapai 85,3% dan 6 komponen untuk 90,3%. Karena informasi tersebar pada beberapa komponen, clustering tetap dilakukan pada 11 fitur z-score, sedangkan PCA dipakai untuk visualisasi dua dimensi dan untuk memahami sumbu perbedaan antar nasabah.",
    "loading": "- PC1 bernilai positif pada `CASH_SHARE` (0,38), `BALANCE` (0,37), `CREDIT_UTIL` (0,37), dan `CASH_ADVANCE_FREQUENCY` (0,33), serta negatif pada `PAYMENT_RATIO` (-0,36), `PRC_FULL_PAYMENT` (-0,29), `PURCHASES_FREQUENCY` (-0,27), dan `INST_SHARE` (-0,27). Sumbu ini membedakan nasabah yang **membawa saldo dan mengandalkan cash advance** dari nasabah yang **aktif bertransaksi dan melunasi tagihan**.\n- PC2 didominasi `BALANCE_FREQUENCY` (0,47), `PURCHASES_FREQUENCY` (0,47), dan `AVG_TICKET` (0,37), yaitu **intensitas aktivitas belanja**.\n- PC3 hampir seluruhnya `CREDIT_LIMIT` (0,80), artinya limit kredit membentuk dimensi tersendiri yang terpisah dari pola perilaku.",
    "elbow": "- **Elbow:** penurunan inertia dari k = 2 ke 3 sebesar 14.575,8, dari 3 ke 4 sebesar 7.158,0, dari 4 ke 5 sebesar 5.327,7, dan dari 5 ke 6 sebesar 3.146,1. Penurunan paling tajam berhenti di sekitar k = 3 sampai 4, setelah itu melandai.\n- **Silhouette:** sangat datar, yaitu 0,272 (k = 2), 0,262 (k = 3), 0,263 (k = 4), lalu menurun menjadi 0,211 pada k = 10. Selisih antara k = 2, 3, dan 4 hanya sekitar 0,01 sehingga silhouette tidak bisa membedakan ketiganya. Nilai sekitar 0,26 berada di batas bawah kategori struktur cluster lemah (0,26 sampai 0,50) menurut pedoman Kaufman dan Rousseeuw (1990), artinya segmen yang terbentuk akan saling tumpang tindih di bagian batasnya.",
    "dendrogram": "Dendrogram membentuk tiga cabang utama. Penggabungan terakhir terjadi pada jarak 230,7 (2 menjadi 1 klaster), 175,0 (3 menjadi 2), 105,3 (4 menjadi 3), dan 100,3 (5 menjadi 4). Lompatan jarak terbesar ada pada pemotongan **3 klaster (69,7)**, disusul 2 klaster (55,7), sedangkan pemotongan **4 klaster hanya 5,0** karena jarak 4 menjadi 3 (105,3) hampir sama dengan 5 menjadi 4 (100,3). Jadi dendrogram paling mendukung K = 3, dan tidak memiliki titik pemisah yang tegas pada K = 4.",
    "keputusan": "Ketiga alat tidak memberi satu jawaban tunggal. Elbow dan dendrogram lebih condong ke K = 3, sedangkan silhouette K = 3 (0,262) dan K = 4 (0,263) praktis sama. Tabel silang memperlihatkan perbedaan keduanya: cluster 1 dan cluster 3 pada K = 4 hampir tidak berubah pada K = 3 (2.399 dari 2.400 dan 3.423 dari 3.475 nasabah), sedangkan cluster 0 (1.043) dan cluster 2 (2.032) sebagian besar menyatu menjadi satu cluster pada K = 3 (965 dan 1.898 nasabah). Artinya K = 3 menggabungkan nasabah yang hampir tidak memakai kartu dengan nasabah yang aktif berbelanja dan melunasi tagihan.\n\nDipilih **K = 4** karena kedua kelompok tersebut membutuhkan strategi yang berbeda (aktivasi untuk yang pasif, retensi untuk yang aktif melunasi), sehingga pemisahan ini bermakna secara bisnis. Perlu dicatat bahwa pilihan K = 4 didasarkan pada pertimbangan kegunaan, bukan pada dukungan statistik yang lebih kuat; K = 3 tetap merupakan alternatif yang sah.",
    "ukuran": "Ukuran cluster K-Means adalah 1.043, 2.400, 2.032, dan 3.475 nasabah, sedangkan Hierarchical Ward menghasilkan 1.668, 1.278, 2.069, dan 3.935 nasabah. Pada K = 4, silhouette K-Means (0,263) lebih tinggi daripada Hierarchical Ward (0,234).",
    "banding": "K-Means memiliki silhouette yang lebih tinggi atau sama dengan Hierarchical Ward pada seluruh nilai k (2 sampai 8). Selisihnya kecil pada k = 2 (0,006) dan k = 3 (0,001), kemudian melebar menjadi 0,029 pada k = 4, 0,037 pada k = 5, dan 0,047 pada k = 8. Silhouette mengukur kekompakan dan keterpisahan cluster, sehingga secara alami cenderung menguntungkan K-Means yang memang meminimalkan jarak ke pusat cluster. Meski demikian, hasilnya konsisten: pada K = 4 K-Means lebih baik, sementara pada K = 3 kedua metode hampir setara.",
    "sebaran": "PC1 dan PC2 hanya mewakili 59,5% varians, sehingga plot ini adalah proyeksi sebagian. Pada K-Means, cluster 1 (nasabah dominan cash advance) tampak sebagai awan memanjang yang cukup terpisah di sisi kanan bawah, sedangkan cluster 2 dan 3 (kelompok yang berbelanja) saling bersinggungan di bagian atas. Cluster 0 berada di sisi kiri dengan sebaran paling tersebar. Hierarchical Ward memberi pembagian yang mirip tetapi dengan batas yang berbeda. Tumpang tindih di antara kelompok pembelanja inilah yang menjelaskan mengapa silhouette hanya sekitar 0,26: ada kelompok yang terpisah jelas, tetapi ada juga wilayah yang bersifat kontinum.",
    "final": "**Keputusan model final: K-Means (K = 4).** Alasannya: (1) silhouette K-Means lebih tinggi daripada Hierarchical Ward pada K = 4 (0,263 vs 0,234) dan tidak lebih rendah pada k lain; (2) K-Means menghasilkan pusat cluster sehingga nasabah baru mudah dipetakan ke segmen terdekat; (3) Hierarchical Ward tetap berguna sebagai pembanding dan lewat dendrogramnya membantu menentukan jumlah klaster.",
    "profil": "- **Cluster 0** (1.043 nasabah; 11,7%): saldo sangat kecil (16,07), belanja kecil dan jarang (158,34; frekuensi 0,17), tanpa cash advance, utilisasi hanya 0,01.\n- **Cluster 1** (2.400; 26,8%): tidak berbelanja sama sekali (`PURCHASES` 0,00) tetapi menarik tunai (median 1.436,93; frekuensi 0,25) dengan saldo 1.686,77, utilisasi 0,66, dan tidak melunasi penuh (0,00).\n- **Cluster 2** (2.032; 22,7%): paling sering berbelanja (frekuensi 0,92), 93% belanjanya lewat cicilan, saldo kecil (92,84), utilisasi 0,03, dan pelunasan penuh median 0,50.\n- **Cluster 3** (3.475; 38,8%): sering berbelanja (frekuensi 0,75) dengan saldo besar (1.430,68), utilisasi 0,50, dan tidak melunasi penuh (0,00).\n\nDua hal menarik: `CREDIT_LIMIT` hampir sama di semua cluster (median 2.700 sampai 3.550), sehingga segmen dibedakan oleh cara memakai kartu, bukan besar limit; dan rata-rata `CASH_ADVANCE` cluster 3 (861,34) jauh di atas mediannya (0), menandakan ada sebagian kecil nasabah di cluster ini yang juga menarik tunai.",
    "zscore": "- **Cluster 0:** `BALANCE_FREQUENCY` (-2,29), `BALANCE` (-1,66), dan `CREDIT_UTIL` (-1,10) sangat rendah, dengan `PAYMENT_RATIO` tinggi (1,38). Saldo hampir tidak bergerak dan hampir tidak ada utang berjalan, profil **pengguna pasif**.\n- **Cluster 1:** `CASH_SHARE` (1,31) dan `CASH_ADVANCE_FREQUENCY` (0,94) tinggi, sedangkan `PURCHASES_FREQUENCY` (-1,16), `AVG_TICKET` (-1,22), dan `INST_SHARE` (-0,90) rendah; saldo (0,60) dan utilisasi (0,66) di atas rata-rata. Profil **ketergantungan pada cash advance**.\n- **Cluster 2:** `PRC_FULL_PAYMENT` (1,31), `PAYMENT_RATIO` (0,87), `PURCHASES_FREQUENCY` (0,83), dan `INST_SHARE` (0,69) tinggi, dengan `BALANCE` (-0,81) dan `CREDIT_UTIL` (-1,00) rendah. Profil **transactor**: aktif berbelanja, memakai cicilan, tidak membawa saldo.\n- **Cluster 3:** `PURCHASES_FREQUENCY` (0,47) dan `AVG_TICKET` (0,52) di atas rata-rata bersama `BALANCE` (0,55) dan `CREDIT_UTIL` (0,45), sementara `PRC_FULL_PAYMENT` (-0,48) rendah. Profil **revolver**: aktif berbelanja tetapi membawa saldo dan jarang melunasi.\n- `CREDIT_LIMIT` hanya berkisar -0,24 sampai 0,07, mengonfirmasi bahwa limit tidak membedakan segmen.",
    "pohon": "Pohon kedalaman 3 mampu menebak cluster dengan akurasi 0,898 pada data latih dan 0,889 pada data uji. Selisihnya sangat kecil sehingga tidak ada tanda overfitting, dan segmen dapat dirumuskan sebagai aturan sederhana. Aturannya berurutan: (1) apakah nasabah dominan cash advance (`CASH_SHARE` z-score di atas 1,16); jika ya, hampir seluruhnya masuk cluster 1 (Cash Advance), kecuali yang saldonya sangat kecil (cluster 0); (2) jika tidak dominan, apakah pembayarannya rendah terhadap saldo (`PAYMENT_RATIO` di bawah 0,19) dengan saldo cukup besar, yang mengarah ke cluster 3 (revolver), sedangkan pembayaran yang memadai dengan saldo sering bergerak mengarah ke cluster 2 (transactor); (3) saldo yang sangat kecil atau jarang bergerak mengarah ke cluster 0 (pasif). Fitur yang paling menentukan adalah `CASH_SHARE` (0,383) dan `PAYMENT_RATIO` (0,351), disusul `BALANCE_FREQUENCY` (0,140) dan `BALANCE` (0,086). Artinya segmen terutama dibedakan oleh **seberapa dominan cash advance** dan **seberapa baik nasabah membayar relatif terhadap saldo**.",
    "penamaan": "Nama diberikan dari median tiap cluster dengan aturan sederhana (frekuensi belanja, frekuensi cash advance, pelunasan penuh), sehingga tetap benar walaupun nomor cluster tertukar. Cluster 0 = **Pengguna Pasif**, cluster 1 = **Pengguna Cash Advance**, cluster 2 = **Transactor (Pelunas Tagihan)**, dan cluster 3 = **Revolver Pembelian**. Jika K diubah, periksa kembali nama yang muncul karena aturan ini dibuat untuk K = 4.",
    "kontribusi": "- **Revolver Pembelian** (38,8% nasabah) menyumbang 55,0% saldo dan 57,9% belanja, segmen terbesar baik dari sisi transaksi maupun utang.\n- **Pengguna Cash Advance** (26,8% nasabah) menyumbang 61,9% seluruh cash advance dan 41,9% saldo, tetapi hanya 1,6% belanja. Pangsa pembayarannya (26,5%) jauh di bawah pangsa saldonya.\n- **Transactor** (22,7% nasabah) menyumbang 36,6% belanja dengan hanya 2,7% saldo, nasabah paling bersih dari sisi utang.\n- **Pengguna Pasif** (11,7% nasabah) hampir tidak berkontribusi (0,4% saldo; 4,0% belanja), tetapi memegang 9,5% total limit.\n- Dua segmen pembawa saldo (Revolver dan Cash Advance) mencakup 65,6% nasabah namun memegang 96,9% saldo. Pangsa limit tiap segmen hampir sebanding dengan pangsa nasabahnya, yang kembali menunjukkan bahwa limit tidak dibedakan menurut perilaku.",
    "kesimpulan": "\n**1. Segmen yang terbentuk.** Nasabah terbagi menjadi empat segmen berdasarkan perilaku penggunaan kartu: **Pengguna Pasif** (11,7%), **Pengguna Cash Advance** (26,8%), **Transactor** (22,7%), dan **Revolver Pembelian** (38,8%). Segmen dibedakan oleh cara memakai kartu (dominasi cash advance, saldo, utilisasi, dan pelunasan), bukan oleh besar limit kredit.\n\n**2. Jumlah klaster dan metode terbaik.** Elbow dan dendrogram lebih condong ke K = 3, silhouette K = 3 dan K = 4 praktis sama (0,262 vs 0,263). K = 4 dipilih karena memisahkan nasabah pasif dari transactor yang membutuhkan strategi berbeda. Antara dua metode, **K-Means lebih baik** daripada Hierarchical Ward (silhouette 0,263 vs 0,234 pada K = 4, dan tidak lebih rendah pada k lain). Silhouette sekitar 0,26 menunjukkan struktur cluster yang lemah, sehingga batas antar segmen pembelanja bersifat tumpang tindih.\n\n**3. Karakteristik dan nilai segmen.** Pengguna Cash Advance menyumbang 61,9% cash advance dengan hampir tanpa belanja; Revolver menyumbang 55,0% saldo dan 57,9% belanja; Transactor memberi 36,6% belanja dengan saldo sangat kecil; Pengguna Pasif hampir tidak berkontribusi. Dua segmen pembawa saldo menguasai 96,9% saldo. Decision tree menunjukkan segmen terutama dibedakan oleh `CASH_SHARE` dan `PAYMENT_RATIO`.\n\n**4. Rekomendasi strategi.**\n- **Pengguna Pasif:** program aktivasi (cashback transaksi pertama, promo merchant).\n- **Pengguna Cash Advance:** pemantauan risiko ketat, tawarkan alternatif pembiayaan berbunga lebih rendah, dorong penggunaan untuk belanja.\n- **Transactor:** pertahankan dengan reward dan cicilan 0%, pertimbangkan kenaikan limit terukur.\n- **Revolver Pembelian:** tawarkan konversi saldo ke cicilan dan pantau rasio pembayaran agar tidak menjadi gagal bayar.\n\n**Keterbatasan:** (1) silhouette rendah sehingga batas antar segmen tidak tegas; (2) pemilihan K = 4 berdasarkan pertimbangan bisnis, bukan dukungan statistik yang lebih kuat dibanding K = 3; (3) dataset tidak memiliki label gagal bayar sehingga klaim risiko hanya indikatif; (4) data berupa potret satu periode.",
}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');
.stApp{{background:radial-gradient(circle at 18% 0%,#1B1F27 0%,{PLAT} 36%,{BG} 100%);color:{INK};}}
.stApp,.stMarkdown p,.stMarkdown li,h1,h2,h3,label,span,div{{font-family:'Manrope',sans-serif;}}
header[data-testid="stHeader"]{{background:rgba(8,9,11,.86);backdrop-filter:blur(12px);
  border-bottom:1px solid rgba(200,205,213,.24);}}
.block-container{{max-width:1360px;padding-top:4.5rem;animation:masuk .6s ease-out;}}
h1,h2,h3{{color:#F3F5F8;}}
h2{{letter-spacing:-.02em;font-weight:800;}}
.kicker{{color:{STEEL};letter-spacing:.18em;font-size:.72rem;font-weight:700;text-transform:uppercase;
  margin-bottom:-.4rem;}}
.ins{{position:relative;overflow:hidden;
  background:linear-gradient(135deg,#171A21 0%,#0E1015 58%,#1C2029 100%);
  border:1px solid rgba(200,205,213,.26);border-left:4px solid {SILVER};
  border-radius:14px;padding:4px 20px;margin:.4rem 0 1.4rem;color:{INK};
  transition:transform .2s cubic-bezier(.22,1,.36,1),border-color .2s,box-shadow .25s;}}
.ins::after{{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(110deg,transparent 30%,rgba(220,225,235,.09) 50%,transparent 70%);
  transform:translateX(-110%);transition:transform .65s ease;}}
.ins:hover{{border-color:rgba(226,230,238,.55);box-shadow:0 12px 28px rgba(0,0,0,.48);}}
.ins:hover::after{{transform:translateX(110%);}}
.ins:active{{transform:scale(.992);}}
[data-testid="stMetric"]{{position:relative;overflow:hidden;
  background:linear-gradient(145deg,#191C24 0%,#0D0F14 60%,#1F232D 100%);
  border:1px solid rgba(200,205,213,.28);border-radius:16px;padding:14px 18px;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .22s,border-color .22s;cursor:pointer;}}
[data-testid="stMetric"] label{{color:{STEEL}!important;}}
[data-testid="stMetricValue"]{{color:#F5F7FA!important;}}
[data-testid="stMetric"]:hover{{transform:translateY(-4px);border-color:{SILVER};
  box-shadow:0 14px 30px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.18);}}
[data-testid="stMetric"]:active{{transform:translateY(0) scale(.965);
  box-shadow:0 4px 10px rgba(0,0,0,.6),inset 0 2px 6px rgba(0,0,0,.55);}}
[data-testid="stPlotlyChart"]{{background:linear-gradient(180deg,#12151C,#0D0F14);
  box-shadow:0 0 0 1px rgba(200,205,213,.22),0 14px 32px rgba(0,0,0,.42);border-radius:16px;
  transition:box-shadow .25s ease,transform .25s ease;}}
[data-testid="stPlotlyChart"]:hover{{box-shadow:0 0 0 1px rgba(218,223,232,.48),0 18px 36px rgba(0,0,0,.55);}}
.stButton button,.stDownloadButton button,.stFormSubmitButton button,[data-testid="stPageLink"] a{{
  background:linear-gradient(135deg,#232732,#12141A)!important;color:#F2F4F8!important;
  border:1px solid rgba(200,205,213,.38)!important;border-radius:12px!important;
  transition:transform .16s cubic-bezier(.22,1,.36,1),box-shadow .2s,border-color .2s,background .2s!important;}}
.stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover,[data-testid="stPageLink"] a:hover{{
  transform:translateY(-2px);border-color:#FFFFFF!important;
  background:linear-gradient(135deg,#2F3442,#181B23)!important;
  box-shadow:0 10px 22px rgba(0,0,0,.5),0 0 0 1px rgba(255,255,255,.15)!important;}}
.stButton button:active,.stDownloadButton button:active,.stFormSubmitButton button:active,[data-testid="stPageLink"] a:active{{
  transform:translateY(1px) scale(.96)!important;
  box-shadow:0 2px 6px rgba(0,0,0,.65),inset 0 2px 6px rgba(0,0,0,.55)!important;}}
button[data-baseweb="tab"]{{color:{STEEL}!important;transition:transform .16s,color .2s,background .2s!important;}}
button[data-baseweb="tab"]:hover{{color:#FFFFFF!important;transform:translateX(2px);}}
button[data-baseweb="tab"]:active{{transform:scale(.96);}}
button[data-baseweb="tab"][aria-selected="true"]{{color:#FFFFFF!important;}}
[data-baseweb="slider"] [role="slider"]{{background:{SILVER}!important;border:2px solid #08090B!important;
  box-shadow:0 0 10px rgba(212,216,224,.55)!important;transition:transform .14s ease,box-shadow .14s ease!important;}}
[data-baseweb="slider"] [role="slider"]:hover{{transform:scale(1.22)!important;}}
[data-baseweb="slider"] [role="slider"]:active{{transform:scale(1.36)!important;
  box-shadow:0 0 0 8px rgba(200,205,213,.22)!important;}}
code{{background:#1B1F27!important;color:#E4E8F0!important;border:1px solid rgba(200,205,213,.18);}}
@keyframes masuk{{from{{opacity:0;transform:translateY(14px)}}}}
@media (prefers-reduced-motion:reduce){{.block-container{{animation:none}}}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
@st.cache_data(show_spinner="Memuat data...")
def muat():
    folder = Path(__file__).parent
    for nama in ["DATASET_FP_DMV.csv", "CC GENERAL.csv"]:
        if (folder / nama).exists():
            return pd.read_csv(folder / nama, sep=None, engine="python")
    return pd.read_csv(DATA_URL, sep=None, engine="python")


@st.cache_resource(show_spinner="Menyiapkan data dan melatih model...")
def olah(raw):
    """Seluruh alur notebook: preprocessing, fitur, z-score, K-Means, PCA."""
    df = raw.copy().set_index("CUST_ID")
    for kol in ["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]:
        df[kol] = df[kol].fillna(df[kol].median())
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)
    bersih = df.copy()

    beli, tarik = df["PURCHASES"] > 0, df["CASH_ADVANCE"] > 0
    df["POLA_PENGGUNAAN"] = np.select(
        [beli & ~tarik, ~beli & tarik, beli & tarik],
        ["Hanya Pembelian", "Hanya Cash Advance", "Pembelian + Cash Advance"], "Tidak Ada Keduanya")

    df["CREDIT_UTIL"] = df["BALANCE"] / df["CREDIT_LIMIT"]
    df["PAYMENT_RATIO"] = df["PAYMENTS"] / (df["BALANCE"] + 1)
    df["CASH_SHARE"] = df["CASH_ADVANCE"] / (df["CASH_ADVANCE"] + df["PURCHASES"])
    df["INST_SHARE"] = df["INSTALLMENTS_PURCHASES"] / df["PURCHASES"]
    df["AVG_TICKET"] = df["PURCHASES"] / df["PURCHASES_TRX"]
    df[FITUR_TURUNAN] = df[FITUR_TURUNAN].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["INST_SHARE"] = df["INST_SHARE"].clip(upper=1)

    scaler = StandardScaler()
    Z = scaler.fit_transform(np.log1p(df[FITUR_FINAL]))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z)
    df["CLUSTER"] = km.labels_

    nama = {}
    med = df.groupby("CLUSTER")[["PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"]].median()
    for c, m in med.iterrows():
        f_beli, f_tarik = m["PURCHASES_FREQUENCY"], m["CASH_ADVANCE_FREQUENCY"]
        if f_beli < 0.3 and f_tarik < 0.05:
            nama[c] = "Pengguna Pasif"
        elif f_beli < 0.3 and f_tarik >= 0.1:
            nama[c] = "Pengguna Cash Advance"
        elif m["PRC_FULL_PAYMENT"] >= 0.3 and f_tarik < 0.1:
            nama[c] = "Transactor (Pelunas Tagihan)"
        else:
            nama[c] = "Revolver Pembelian"
    df["SEGMEN"] = df["CLUSTER"].map(nama)
    pca = PCA(random_state=42).fit(Z)
    return dict(df=df, bersih=bersih, Z=Z, scaler=scaler, km=km, nama=nama, pca=pca, PC=pca.transform(Z))


@st.cache_data(show_spinner="Mengevaluasi jumlah klaster (sekitar 20 detik, sekali saja)...")
def evaluasi(Z):
    tautan = linkage(Z, method="ward")
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        ward = silhouette_score(Z, fcluster(tautan, t=k, criterion="maxclust") - 1) if k <= 8 else np.nan
        baris.append((k, m.inertia_, silhouette_score(Z, m.labels_), ward))
    tabel = pd.DataFrame(baris, columns=["k", "inertia", "K-Means", "Hierarchical Ward"])
    tabel["penurunan_inertia"] = tabel["inertia"].diff().abs()
    return tabel, tautan


@st.cache_data(show_spinner="Menyiapkan file Excel...")
def ke_excel(tabel):
    wadah = io.BytesIO()
    tabel.to_excel(wadah)
    return wadah.getvalue()


try:
    raw = muat()
except Exception as galat:  # tampilkan pesan jelas bila unduhan gagal
    st.error(f"Data tidak bisa diambil ({galat}). Muat ulang halaman beberapa saat lagi.")
    st.stop()

M = olah(raw)
df, Z, PC = M["df"], M["Z"], M["PC"]
urutan = [s for s in SEGMEN if s in set(df["SEGMEN"])]
warna = {s: SEGMEN[s]["warna"] for s in urutan}
jumlah = df["SEGMEN"].value_counts()
var_ratio = M["pca"].explained_variance_ratio_


# ---------------------------------------------------------------- alat bantu
def ribuan(n):
    return f"{int(n):,}".replace(",", ".")


def gaya(fig, tinggi=400):
    fig.update_layout(height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, family="Manrope, sans-serif"), legend_title_text="",
                      margin=dict(l=70, r=25, t=50, b=55),
                      hoverlabel=dict(bgcolor="#151820", font_color="#F2F4F8", bordercolor=SILVER))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#3A404D", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#3A404D", automargin=True)
    return fig


def grafik(fig, tinggi=400):
    st.plotly_chart(gaya(fig, tinggi), width="stretch", theme=None, config={"displaylogo": False})


def bagian(kicker, judul):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.subheader(judul)


def insight(kunci):
    with st.container():
        st.markdown(f"<div class='ins'>\n\n{TEKS[kunci]}\n\n</div>", unsafe_allow_html=True)


def tabel(data, **kw):
    st.dataframe(data, width="stretch", **{"height": "content", **kw})


def peta_panas(data, tinggi, teks=".2f", zmin=None, zmax=None, skala=DIVERGING, tengah=0):
    fig = px.imshow(data, text_auto=teks, aspect="auto", color_continuous_scale=skala,
                    color_continuous_midpoint=tengah, zmin=zmin, zmax=zmax)
    fig.update_traces(xgap=2, ygap=2)
    fig.update_xaxes(tickangle=-40, showgrid=False, title="")
    fig.update_yaxes(showgrid=False, title="")
    grafik(fig, tinggi)


# ================================================================ BERANDA
BERANDA = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Manrope',sans-serif;color:#E8EBF0;background:transparent;overflow:hidden;padding:2px}
.panel{position:relative;border:1px solid rgba(200,205,213,.32);border-radius:28px;overflow:hidden;
  background:linear-gradient(125deg,#07080B 0%,#14171F 26%,#0B0D11 48%,#222631 70%,#0A0C10 100%);
  background-size:260% 260%;animation:logam 14s ease-in-out infinite alternate;
  box-shadow:inset 0 1px 0 rgba(232,235,240,.22),0 22px 48px rgba(0,0,0,.55)}
.kepala{text-align:center;padding:42px 24px 6px}
.kicker{font-size:12px;letter-spacing:.3em;font-weight:700;color:#9AA2B0}
h1{font-size:clamp(30px,4.6vw,62px);line-height:1.08;letter-spacing:-.035em;font-weight:800;margin:12px auto;
  background:linear-gradient(100deg,#7E8594 12%,#F7F9FC 38%,#9EA6B5 54%,#F2F5FA 74%,#7E8594 92%);
  background-size:250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;
  animation:kilau 7s linear infinite}
.sub{color:#A3AAB8;max-width:640px;margin:0 auto;line-height:1.7}
.mode{display:inline-flex;gap:4px;background:#0C0E13;border:1px solid rgba(200,205,213,.28);border-radius:40px;
  padding:5px;margin-top:22px;flex-wrap:wrap;justify-content:center}
button{font-family:inherit;border:0;background:transparent;border-radius:30px;padding:9px 18px;font-weight:700;
  font-size:13px;color:#9CA3B2;cursor:pointer;transition:transform .16s cubic-bezier(.22,1,.36,1),background .2s,color .2s,box-shadow .2s}
button:hover{color:#FFFFFF;background:rgba(200,205,213,.10)}
button:active{transform:scale(.92)}
button.on{background:linear-gradient(135deg,#F0F3F8,#AEB5C2);color:#090A0E;
  box-shadow:0 6px 16px rgba(200,205,213,.25)}
.kanvas{position:relative;height:440px;touch-action:none}
canvas{width:100%;height:100%;display:block;cursor:grab}
canvas:active{cursor:grabbing}
.tip{position:absolute;display:none;pointer-events:none;background:#12151C;color:#E8EBF0;
  border:1px solid rgba(200,205,213,.42);border-radius:12px;padding:9px 13px;font-size:12px;line-height:1.6;
  box-shadow:0 12px 28px rgba(0,0,0,.62);white-space:nowrap;z-index:5}
.ket{text-align:center;font-size:12px;color:#9BA3B2;padding:0 16px 18px;min-height:36px}
.kartu{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.k{--mx:50%;--my:50%;position:relative;overflow:hidden;
  background:radial-gradient(240px circle at var(--mx) var(--my),rgba(220,226,238,.16),transparent 65%),
    linear-gradient(145deg,#171A22,#0D0F14 58%,#1D212B);
  border:1px solid rgba(200,205,213,.28);border-radius:20px;padding:20px;cursor:pointer;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .25s,border-color .25s;animation:naik .7s both}
.k::before{content:"";position:absolute;left:0;top:0;right:0;height:4px;background:var(--c)}
.k::after{content:"";position:absolute;top:-60%;left:-70%;width:40%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(232,236,245,.26),transparent);transition:left .7s}
.k:hover,.k.pilih{transform:translateY(-6px);box-shadow:0 18px 34px rgba(0,0,0,.6);border-color:var(--c)}
.k:hover::after{left:140%}
.k:active{transform:translateY(-1px) scale(.965)}
.k h3{font-size:14px;color:#F3F5F9;display:flex;gap:8px;align-items:center;min-height:38px}
.k h3 i{flex:0 0 11px;height:11px;border-radius:50%;background:var(--c)}
.k .p{font-size:40px;font-weight:800;letter-spacing:-.03em;color:#FFFFFF}
.k .j{font-size:12px;color:#9CA4B2;margin-bottom:10px}
.k dl{display:grid;grid-template-columns:1fr auto;gap:4px 8px;font-size:12px;
  border-top:1px solid rgba(200,205,213,.22);padding-top:10px}
.k dt{color:#969EAD}.k dd{font-weight:700;text-align:right;color:#EAEDF3}
@keyframes logam{to{background-position:100% 100%}}
@keyframes kilau{to{background-position:-250% 0}}
@keyframes naik{from{opacity:0;translate:0 22px}}
@media(max-width:900px){.kartu{grid-template-columns:1fr 1fr}.kanvas{height:420px}.k{padding:14px}.k .p{font-size:30px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class="panel">
  <div class="kepala">
    <div class="kicker">FINAL PROJECT · DATA MINING &amp; VISUALISASI</div>
    <h1>Empat wajah nasabah<br>kartu kredit.</h1>
    <p class="sub">Setiap titik adalah satu dari __N__ nasabah. Ubah susunannya, arahkan kursor ke titik,
      atau pilih kartu segmen untuk menyorotinya.</p>
    <div class="mode" id="mode">
      <button data-m="awan">Semua nasabah</button><button data-m="segmen">4 segmen</button>
      <button data-m="pca">Peta PCA</button><button data-m="porsi">Porsi</button></div>
  </div>
  <div class="kanvas"><canvas id="c"></canvas><div class="tip" id="tip"></div></div>
  <div class="ket" id="ket"></div>
</div>
<div class="kartu" id="kartu"></div>
<script>
const S=__SEG__, P=__TITIK__;   // P = [id, segmen, pc1, pc2, saldo, belanja, tarik]
const cv=document.getElementById('c'), x=cv.getContext('2d'), tip=document.getElementById('tip');
const tenang=matchMedia('(prefers-reduced-motion: reduce)').matches;
const N=P.length, pos=new Float32Array(N*2), tuju=new Float32Array(N*2), grup=S.map(()=>[]);
P.forEach((p,i)=>grup[p[1]].push(i));
const urut=grup.flat(), acak=P.map((_,i)=>[Math.sqrt(((i*7919)%N)/N),i*2.399963]);
const batas=k=>{const a=P.map(p=>p[k]).sort((u,v)=>u-v);return [a[0],a[N-1]]};
const bx=batas(2), by=batas(3);
let W,H,mode='awan',sorot=-1,kunci=-1,t=0;
let seret=false,px=-999,py=-999,vx=0,vy=0,geserX=0,geserY=0,gelombang=null;
const KET={awan:'Sebelum segmentasi: semua nasabah bercampur.',
  segmen:'K-Means (K = 4) mengelompokkan nasabah menurut cara memakai kartunya. Luas lingkaran sebanding dengan jumlah.',
  pca:'Posisi asli pada PC1 (kanan = makin membawa saldo dan cash advance) dan PC2 (atas/bawah = intensitas belanja).',
  porsi:'Setiap titik satu nasabah, diurutkan per segmen.'};
function susun(){
  const sempit=W<700;
  if(mode==='segmen'){const kol=sempit?2:4,br=Math.ceil(4/kol),maks=Math.max(...grup.map(g=>g.length));
    const R=Math.min(W/kol*.42,H/br*.38);
    grup.forEach((g,s)=>{const cx=W/kol*(s%kol+.5),cy=H/br*(Math.floor(s/kol)+.5)-10,r=R*Math.sqrt(g.length/maks);
      g.forEach((i,n)=>{const d=r*Math.sqrt((n+.5)/g.length),a=n*2.399963;
        tuju[2*i]=cx+d*Math.cos(a);tuju[2*i+1]=cy+d*Math.sin(a);});});}
  else if(mode==='pca'){const m=26;P.forEach((p,i)=>{
      tuju[2*i]=m+(p[2]-bx[0])/(bx[1]-bx[0])*(W-2*m);tuju[2*i+1]=H-m-(p[3]-by[0])/(by[1]-by[0])*(H-2*m);});}
  else if(mode==='porsi'){const lw=W*.92,lh=H*.86,j=Math.sqrt(lw*lh/N),br=Math.floor(lh/j),kol=Math.ceil(N/br);
    const jx=Math.min(j,lw/kol),x0=(W-kol*jx)/2,y0=(H-br*j)/2;
    urut.forEach((i,n)=>{tuju[2*i]=x0+Math.floor(n/br)*jx;tuju[2*i+1]=y0+(n%br)*j;});}
}
function gambar(){
  t+=tenang?0:.0016;
  geserX*=.94;geserY*=.94;vx*=.88;vy*=.88;
  if(mode==='awan'){const rx=W*.46,ry=H*.45;for(let i=0;i<N;i++){const [r,a]=acak[i];
      tuju[2*i]=W/2+r*rx*Math.cos(a+t*(1.6-r));tuju[2*i+1]=H/2+r*ry*Math.sin(a+t*(1.6-r));}}
  for(let i=0;i<N;i++){
    const ix=2*i,iy=ix+1;
    let tx=tuju[ix]+geserX,ty=tuju[iy]+geserY;
    if(seret){
      const dx=pos[ix]-px,dy=pos[iy]-py,d2=dx*dx+dy*dy;
      if(d2<14400&&d2>1){const f=(1-Math.sqrt(d2)/120)*18;tx+=dx/Math.sqrt(d2)*f+vx*.45;ty+=dy/Math.sqrt(d2)*f+vy*.45;}
    }
    pos[ix]+=(tx-pos[ix])*(tenang?1:.085);
    pos[iy]+=(ty-pos[iy])*(tenang?1:.085);
  }
  x.clearRect(0,0,W,H);
  const aktif=kunci>=0?kunci:sorot, u=W<700?2:2.6;
  grup.forEach((g,s)=>{x.fillStyle=(mode==='awan'&&aktif<0)?'#B8C0CC':S[s].warna;
    x.globalAlpha=aktif<0?.82:(aktif===s?.95:.08);
    for(const i of g) x.fillRect(pos[2*i]-u/2,pos[2*i+1]-u/2,u,u);});
  if(gelombang){
    gelombang.r+=14;gelombang.a*=.91;
    x.globalAlpha=gelombang.a;x.strokeStyle='#E6EBF2';x.lineWidth=1.8;
    x.beginPath();x.arc(gelombang.x,gelombang.y,gelombang.r,0,Math.PI*2);x.stroke();
    if(gelombang.a<.02)gelombang=null;
  }
  x.globalAlpha=1;
  if(mode==='segmen'){const kol=W<700?2:4,br=Math.ceil(4/kol);x.textAlign='center';x.fillStyle='#E8EBF0';
    x.font='700 12px Manrope,sans-serif';
    S.forEach((s,n)=>x.fillText(s.pendek+' · '+s.porsi,W/kol*(n%kol+.5)+geserX,H/br*(Math.floor(n/kol)+1)-12+geserY));}
  requestAnimationFrame(gambar);
}
function ukur(){const d=devicePixelRatio||1,r=cv.getBoundingClientRect();W=r.width;H=r.height;
  cv.width=W*d;cv.height=H*d;x.setTransform(d,0,0,d,0,0);susun();}
function setel(m){mode=m;document.getElementById('ket').textContent=KET[m];
  document.querySelectorAll('#mode button').forEach(b=>b.classList.toggle('on',b.dataset.m===m));susun();}
let putar=tenang?0:setInterval(()=>{const u=['awan','segmen','pca','porsi'];setel(u[(u.indexOf(mode)+1)%4])},6500);
const henti=()=>clearInterval(putar);
document.querySelectorAll('#mode button').forEach(b=>b.onclick=()=>{henti();setel(b.dataset.m)});
const uang=v=>'$'+v.toLocaleString('id-ID');
cv.onpointerdown=e=>{henti();seret=true;const r=cv.getBoundingClientRect();px=e.clientX-r.left;py=e.clientY-r.top;
  gelombang={x:px,y:py,r:8,a:.75};};
addEventListener('pointerup',()=>{seret=false;});
cv.onpointermove=e=>{henti();const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  if(seret){vx=mx-px;vy=my-py;geserX=Math.max(-55,Math.min(55,geserX+vx*.45));geserY=Math.max(-35,Math.min(35,geserY+vy*.45));px=mx;py=my;}
  let dk=81,pilih=-1;
  for(let i=0;i<N;i++){if(kunci>=0&&P[i][1]!==kunci)continue;const d=(pos[2*i]-mx)**2+(pos[2*i+1]-my)**2;if(d<dk){dk=d;pilih=i}}
  if(pilih<0){tip.style.display='none';return}const p=P[pilih];
  tip.innerHTML=`<b>${p[0]}</b><br><span style="color:${S[p[1]].warna}">●</span> ${S[p[1]].nama}<br>Saldo ${uang(p[4])}<br>Belanja ${uang(p[5])}<br>Cash advance ${uang(p[6])}`;
  tip.style.display='block';tip.style.left=Math.min(mx+14,W-tip.offsetWidth-6)+'px';
  tip.style.top=Math.min(my+14,H-tip.offsetHeight-6)+'px';};
cv.onpointerleave=()=>tip.style.display='none';
document.getElementById('kartu').innerHTML=S.map((s,n)=>`<div class="k" style="--c:${s.warna};animation-delay:${n*.12}s">
  <h3><i></i>${s.nama}</h3><div class="p">${s.porsi}</div><div class="j">${s.n} nasabah. ${s.ciri}</div>
  <dl><dt>Saldo (median)</dt><dd>${s.saldo}</dd><dt>Belanja (median)</dt><dd>${s.belanja}</dd>
  <dt>Cash advance (median)</dt><dd>${s.tarik}</dd><dt>Utilisasi (median)</dt><dd>${s.util}</dd></dl></div>`).join('');
document.querySelectorAll('.k').forEach((k,n)=>{
  k.onmousemove=e=>{const r=k.getBoundingClientRect();k.style.setProperty('--mx',(e.clientX-r.left)+'px');k.style.setProperty('--my',(e.clientY-r.top)+'px');};
  k.onmouseenter=()=>sorot=n;k.onmouseleave=()=>sorot=-1;
  k.onclick=()=>{henti();kunci=kunci===n?-1:n;document.querySelectorAll('.k').forEach((e,i)=>e.classList.toggle('pilih',i===kunci));
    if(kunci>=0&&mode==='awan')setel('segmen');};});
addEventListener('resize',ukur);ukur();
for(let i=0;i<N;i++){pos[2*i]=W/2;pos[2*i+1]=H/2}
setel('awan');gambar();
if(!tenang)setTimeout(()=>{if(mode==='awan')setel('segmen')},2600); else setel('segmen');
</script></body></html>"""


def hal_beranda():
    seg = []
    for s in urutan:
        g = df[df["SEGMEN"] == s]
        seg.append(dict(
            nama=s, pendek=s.replace(" (Pelunas Tagihan)", "").replace("Pengguna Cash", "Cash"),
            warna=warna[s], ciri=SEGMEN[s]["ciri"], n=ribuan(jumlah[s]), porsi=f"{jumlah[s] / len(df):.1%}",
            saldo=f"${g['BALANCE'].median():,.0f}", belanja=f"${g['PURCHASES'].median():,.0f}",
            tarik=f"${g['CASH_ADVANCE'].median():,.0f}", util=f"{g['CREDIT_UTIL'].median():.0%}"))
    indeks = df["SEGMEN"].map({s: i for i, s in enumerate(urutan)})
    titik = [[i, int(s), round(float(a), 2), round(float(b), 2), int(x), int(y), int(z)]
             for i, s, a, b, x, y, z in zip(df.index, indeks, PC[:, 0], PC[:, 1], df["BALANCE"],
                                            df["PURCHASES"], df["CASH_ADVANCE"])]
    st.iframe(BERANDA.replace("__N__", ribuan(len(df))).replace("__SEG__", json.dumps(seg))
              .replace("__TITIK__", json.dumps(titik, separators=(",", ":"))), height="content")

    bagian("Rumusan masalah", "Pertanyaan yang dijawab")
    insight("rumusan")
    a, b, c, d = st.columns(4)
    a.metric("Nasabah", ribuan(len(df)))
    b.metric("Variabel asli", raw.shape[1])
    c.metric("Fitur final", len(FITUR_FINAL))
    d.metric("Segmen", len(urutan))
    bagian("Jelajahi", "Isi analisis")
    kolom = st.columns(3)
    for n, hal in enumerate(HALAMAN[1:]):
        kolom[n % 3].page_link(hal, label=f"**{hal.title}** →")


# ================================================================ DATA & PREPROCESSING
def hal_data():
    st.header("Data dan preprocessing")
    st.markdown("Mengecek duplikat dan missing value, menangani nilai yang tidak wajar, serta melihat outlier.")
    a, b, c, d = st.columns(4)
    a.metric("Jumlah baris", ribuan(raw.shape[0]))
    b.metric("Jumlah kolom", raw.shape[1])
    c.metric("Baris duplikat", int(raw.duplicated().sum()))
    d.metric("CUST_ID duplikat", int(raw["CUST_ID"].duplicated().sum()))
    t1, t2 = st.tabs(["Contoh data", "Struktur kolom"])
    with t1:
        tabel(raw.head(), hide_index=True)
    with t2:
        tabel(pd.DataFrame({"Tipe": raw.dtypes.astype(str), "Terisi": raw.notna().sum(),
                            "Kosong": raw.isna().sum()}), height=380)

    bagian("Missing value", "Nilai kosong hanya pada dua variabel")
    kosong = raw.isna().sum()
    kosong = kosong[kosong > 0].sort_values()
    a, b = st.columns([3, 2])
    with a:
        fig = px.bar(x=kosong.values, y=kosong.index, orientation="h", color_discrete_sequence=[ACCENT],
                     text=[f"{v} ({v / len(raw):.2%})" for v in kosong.values],
                     labels={"x": "Jumlah baris kosong", "y": ""})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, kosong.max() * 1.25])
        grafik(fig, 260)
    with b:
        mp = raw["MINIMUM_PAYMENTS"].isna()
        st.metric("MINIMUM_PAYMENTS kosong dengan PAYMENTS = 0",
                  f"{(raw.loc[mp, 'PAYMENTS'] == 0).mean():.1%}")
        st.metric("CASH_ADVANCE_FREQUENCY di atas 1 (dibatasi)",
                  f"{int((raw['CASH_ADVANCE_FREQUENCY'] > 1).sum())} baris")
    insight("missing")
    insight("imputasi")

    bagian("Outlier", "Aturan IQR pada empat variabel nominal")
    kol = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS"]
    q1, q3 = df[kol].quantile(.25), df[kol].quantile(.75)
    out = ((df[kol] < q1 - 1.5 * (q3 - q1)) | (df[kol] > q3 + 1.5 * (q3 - q1))).sum()
    fig = px.bar(x=out.index, y=out.values, color_discrete_sequence=[ACCENT],
                 text=[f"{v:,} ({v / len(df):.2%})" for v in out.values], labels={"x": "", "y": "Jumlah outlier"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, out.max() * 1.2])
    grafik(fig, 320)
    fig = make_subplots(rows=2, cols=4, vertical_spacing=.12, horizontal_spacing=.07,
                        subplot_titles=[f"{k} (asli)" for k in kol] + [f"{k} (log1p)" for k in kol])
    for i, k in enumerate(kol):
        fig.add_trace(go.Box(y=df[k], marker_color=STEEL, name=k, boxpoints="outliers"), 1, i + 1)
        fig.add_trace(go.Box(y=np.log1p(df[k]), marker_color="#6EA8FE", name=k), 2, i + 1)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font_size=12)
    grafik(fig, 620)
    insight("outlier")


# ================================================================ EKSPLORASI
def hal_eda():
    st.header("Eksplorasi data")
    numerik = M["bersih"].columns.tolist()
    bagian("Statistik deskriptif", "Rata-rata jauh di atas median")
    ringkas = M["bersih"].describe().T
    ringkas["skewness"] = M["bersih"].skew()
    tabel(ringkas.round(2), height=420)
    sk = ringkas["skewness"].sort_values()
    fig = px.bar(x=sk.values, y=sk.index, orientation="h", color_discrete_sequence=[ACCENT],
                 labels={"x": "Skewness", "y": ""})
    grafik(fig, 480)
    insight("deskriptif")

    bagian("Distribusi", "Sebaran enam variabel utama")
    fitur = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT"]
    fig = make_subplots(rows=2, cols=3, vertical_spacing=.16, horizontal_spacing=.07, subplot_titles=[
        f"{k} (skew {df[k].skew():.2f} · median {df[k].median():,.1f})" for k in fitur])
    for i, k in enumerate(fitur):
        isi, tepi = np.histogram(df[k], bins=40)
        r, c = i // 3 + 1, i % 3 + 1
        fig.add_trace(go.Bar(x=(tepi[:-1] + tepi[1:]) / 2, y=isi, width=np.diff(tepi) * .9, marker_color=ACCENT,
                             hovertemplate="%{x:,.1f}: %{y} nasabah<extra></extra>"), r, c)
        fig.add_vline(x=df[k].median(), line_dash="dash", line_color="#D6655E", row=r, col=c)
    fig.update_layout(showlegend=False)
    fig.update_annotations(font_size=12)
    grafik(fig, 580)
    insight("distribusi")

    bagian("Korelasi", "Korelasi antar variabel (data log1p)")
    peta_panas(np.log1p(M["bersih"][numerik]).corr(), 720, zmin=-1, zmax=1)
    insight("korelasi")

    bagian("Pola penggunaan", "Belanja, tarik tunai, atau keduanya")
    pola = df["POLA_PENGGUNAAN"].value_counts()
    fig = px.bar(x=pola.index, y=pola.values / len(df) * 100, color_discrete_sequence=[ACCENT],
                 text=[f"{v / len(df):.1%} · {ribuan(v)}" for v in pola.values],
                 labels={"x": "", "y": "Persen nasabah"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, pola.max() / len(df) * 118])
    grafik(fig, 360)
    insight("pola")


# ================================================================ FITUR & PCA
def hal_fitur():
    st.header("Rekayasa fitur dan PCA")
    st.markdown("Membuat fitur rasio perilaku, memilih fitur yang tidak redundan, lalu melakukan "
                "`log1p` dan standardisasi (z-score).")
    bagian("Fitur turunan", "Lima rasio perilaku")
    tabel(pd.DataFrame([
        ("CREDIT_UTIL", "BALANCE / CREDIT_LIMIT", "Seberapa besar saldo terhadap limit"),
        ("PAYMENT_RATIO", "PAYMENTS / (BALANCE + 1)", "Pembayaran relatif terhadap saldo"),
        ("CASH_SHARE", "CASH_ADVANCE / (CASH_ADVANCE + PURCHASES)", "Porsi cash advance"),
        ("INST_SHARE", "INSTALLMENTS_PURCHASES / PURCHASES (maks. 1)", "Porsi pembelian cicilan"),
        ("AVG_TICKET", "PURCHASES / PURCHASES_TRX", "Rata-rata nilai per transaksi"),
    ], columns=["Fitur", "Rumus", "Makna"]), hide_index=True)
    st.caption("Pembagian dengan nol menghasilkan NaN/inf dan diganti 0 (tidak ada aktivitas).")
    tabel(df[FITUR_TURUNAN].describe().T.round(2))
    insight("turunan")

    bagian("Seleksi fitur", "Pasangan yang terlalu mirip")
    asli = [k for k in M["bersih"].columns if k != "TENURE"]
    kor = np.log1p(M["bersih"][asli]).corr()
    pasang = [(f"{a} × {b}", kor.loc[a, b]) for i, a in enumerate(asli) for b in asli[i + 1:]
              if abs(kor.loc[a, b]) > .85]
    pasang = pd.DataFrame(pasang, columns=["pasangan", "korelasi"]).sort_values("korelasi")
    fig = px.bar(pasang, x="korelasi", y="pasangan", orientation="h", color_discrete_sequence=[ACCENT],
                 text_auto=".2f", labels={"pasangan": ""})
    fig.update_xaxes(range=[0, 1])
    grafik(fig, 340)
    a, b = st.columns(2)
    a.metric("Nasabah dengan TENURE = 12", f"{(df['TENURE'] == 12).mean():.1%}")
    b.metric("Jumlah fitur final", len(FITUR_FINAL))
    st.markdown(" ".join(f"`{f}`" for f in FITUR_FINAL))
    insight("seleksi")

    bagian("Transformasi", "Skewness sebelum dan sesudah log1p")
    awal, akhir = df[FITUR_FINAL].skew(), np.log1p(df[FITUR_FINAL]).skew()
    fig = go.Figure()
    for f in FITUR_FINAL:
        fig.add_scatter(x=[awal[f], akhir[f]], y=[f, f], mode="lines", line=dict(color="#49505F", width=3),
                        showlegend=False, hoverinfo="skip")
    for nama, data, w in [("Asli", awal, "#E5B24C"), ("log1p", akhir, "#6EA8FE")]:
        fig.add_scatter(x=data.values, y=data.index, mode="markers", name=nama,
                        marker=dict(size=11, color=w, line=dict(width=2, color=PANEL)))
    fig.update_xaxes(title="Skewness")
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    grafik(fig, 460)
    st.caption(f"Ukuran data clustering: {ribuan(Z.shape[0])} baris × {Z.shape[1]} fitur. "
               f"Rata-rata kolom Z = {abs(Z.mean()):.3f}, standar deviasi = {Z.std():.3f}.")
    tabel(pd.DataFrame({"skew_asli": awal, "skew_log1p": akhir}).round(2))
    insight("transformasi")

    bagian("PCA", "Struktur variansi")
    st.markdown("PCA dipakai untuk memahami struktur data dan memvisualisasikan cluster, "
                "bukan sebagai input clustering.")
    pc = [f"PC{i + 1}" for i in range(len(var_ratio))]
    fig = go.Figure([go.Bar(x=pc, y=var_ratio * 100, name="Varians tiap komponen", marker_color=ACCENT),
                     go.Scatter(x=pc, y=np.cumsum(var_ratio) * 100, name="Varians kumulatif",
                                mode="lines+markers", line=dict(color="#E5B24C", width=2))])
    fig.update_yaxes(title="Varians (%)")
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    grafik(fig, 380)
    tabel(pd.DataFrame({"komponen": pc, "varians_pct": var_ratio * 100,
                        "kumulatif_pct": np.cumsum(var_ratio) * 100}).round(1), hide_index=True)
    insight("pca")
    bagian("Loading", "Empat komponen utama pertama")
    peta_panas(pd.DataFrame(M["pca"].components_[:4].T, index=FITUR_FINAL, columns=pc[:4]), 520)
    insight("loading")


# ================================================================ KLASTER & MODEL
def sebaran_2d(label, judul_grafik, palet):
    fig = go.Figure()
    for k in range(4):
        m = label == k
        fig.add_trace(go.Scattergl(x=PC[m, 0], y=PC[m, 1], mode="markers", name=f"Cluster {k}",
                                   marker=dict(size=4, color=palet[k], opacity=.65)))
    fig.update_layout(title=judul_grafik, legend=dict(orientation="h", y=-.18))
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2")
    grafik(fig, 500)


def hal_model():
    st.header("Jumlah klaster dan pemodelan")
    st.markdown("Menggunakan **elbow** dan **silhouette** (K-Means) serta **dendrogram** (Hierarchical Ward).")
    ev, tautan = evaluasi(Z)
    bagian("Elbow dan silhouette", "Berapa klaster yang masuk akal?")
    a, b = st.columns(2)
    with a:
        fig = px.line(ev, x="k", y="inertia", markers=True, title="Elbow (inertia)",
                      color_discrete_sequence=[ACCENT])
        grafik(fig, 360)
    with b:
        fig = px.line(ev, x="k", y="K-Means", markers=True, title="Silhouette K-Means",
                      color_discrete_sequence=["#6EA8FE"], labels={"K-Means": "silhouette"})
        grafik(fig, 360)
    tabel(ev[["k", "inertia", "K-Means", "penurunan_inertia"]].rename(columns={"K-Means": "silhouette"}).round(3),
          hide_index=True)
    insight("elbow")

    bagian("Dendrogram", "Hierarchical Ward, 20 cabang terakhir")
    d = dendrogram(tautan, truncate_mode="lastp", p=20, no_plot=True)
    fig = go.Figure()
    for x, y in zip(d["icoord"], d["dcoord"]):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=ACCENT, width=2), showlegend=False,
                        hovertemplate="jarak %{y:.1f}<extra></extra>")
    fig.update_xaxes(tickvals=list(range(5, 10 * len(d["ivl"]), 10)), ticktext=d["ivl"],
                     title="Jumlah nasabah di cabang", showgrid=False)
    fig.update_yaxes(title="Jarak Ward")
    grafik(fig, 440)
    jarak = tautan[-6:, 2][::-1]
    a, b = st.columns(2)
    with a:
        fig = px.bar(x=[f"{i + 2} → {i + 1}" for i in range(5)], y=jarak[:5], text_auto=".1f",
                     color_discrete_sequence=[STEEL], title="Jarak penggabungan terakhir",
                     labels={"x": "Klaster digabung", "y": "Jarak"})
        grafik(fig, 340)
    with b:
        lompat = [jarak[k - 2] - jarak[k - 1] for k in range(2, 7)]
        fig = px.bar(x=[f"K = {k}" for k in range(2, 7)], y=lompat, text_auto=".1f",
                     color_discrete_sequence=[ACCENT], title="Lompatan jarak per pemotongan",
                     labels={"x": "", "y": "Lompatan"})
        grafik(fig, 340)
    insight("dendrogram")

    bagian("Keputusan K", "Tabel silang K = 4 (baris) dan K = 3 (kolom)")
    k3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Z)
    silang = pd.crosstab(df["CLUSTER"].to_numpy(), k3)
    silang.index = [f"K4 cluster {i}" for i in silang.index]
    silang.columns = [f"K3 cluster {i}" for i in silang.columns]
    peta_panas(silang, 340, teks="d", skala=[[0, "#12151C"], [1, "#C8CDD5"]], tengah=None)
    insight("keputusan")

    bagian("Pemodelan", "K-Means vs Hierarchical Ward")
    label_hc = fcluster(tautan, t=4, criterion="maxclust") - 1
    k4 = ev.set_index("k").loc[4]
    a, b = st.columns(2)
    a.metric("Silhouette K-Means (K = 4)", f"{k4['K-Means']:.3f}")
    b.metric("Silhouette Hierarchical Ward (K = 4)", f"{k4['Hierarchical Ward']:.3f}")
    ukuran = pd.DataFrame({"K-Means": np.bincount(df["CLUSTER"]), "Hierarchical Ward": np.bincount(label_hc)},
                          index=[f"Cluster {i}" for i in range(4)])
    a, b = st.columns(2)
    with a:
        fig = px.bar(ukuran, barmode="group", text_auto=True, title="Ukuran cluster",
                     color_discrete_sequence=["#6EA8FE", "#E5B24C"], labels={"index": "", "value": "Nasabah"})
        fig.update_layout(legend=dict(orientation="h", y=-.15))
        grafik(fig, 400)
    with b:
        fig = px.line(ev[ev["k"] <= 8], x="k", y=["K-Means", "Hierarchical Ward"], markers=True,
                      title="Silhouette untuk beberapa k", color_discrete_sequence=["#6EA8FE", "#E5B24C"],
                      labels={"value": "silhouette"})
        fig.update_layout(legend=dict(orientation="h", y=-.2))
        grafik(fig, 400)
    insight("ukuran")
    tabel(ev.loc[ev["k"] <= 8, ["k", "K-Means", "Hierarchical Ward"]].round(3), hide_index=True)
    insight("banding")

    bagian("Visualisasi cluster", f"Proyeksi PCA, PC1 + PC2 = {var_ratio[:2].sum():.1%} varians")
    palet = [warna[M["nama"][k]] for k in range(4)]
    # warna klaster Ward disamakan dengan klaster K-Means yang paling banyak beririsan
    _, pasangan = linear_sum_assignment(pd.crosstab(label_hc, df["CLUSTER"].to_numpy()).to_numpy(), maximize=True)
    a, b = st.columns(2)
    with a:
        sebaran_2d(df["CLUSTER"].to_numpy(), "K-Means (K = 4)", palet)
    with b:
        sebaran_2d(label_hc, "Hierarchical Ward (K = 4)", [palet[j] for j in pasangan])
    st.caption("Warna pada Ward mengikuti klaster K-Means yang paling mirip; nomor klasternya tetap milik Ward.")
    insight("sebaran")

    st.markdown("**Tampilan 3D** (tekan ▶ Putar, atau seret dengan mouse)")
    fig = go.Figure()
    for s in urutan:
        m = (df["SEGMEN"] == s).to_numpy()
        fig.add_scatter3d(x=PC[m, 0], y=PC[m, 1], z=PC[m, 2], mode="markers", name=s, text=df.index[m],
                          hovertemplate="%{text}<extra>" + s + "</extra>",
                          marker=dict(size=2.2, color=warna[s], opacity=.78))
    fig.frames = [go.Frame(layout=dict(scene_camera_eye=dict(x=1.7 * np.cos(t), y=1.7 * np.sin(t), z=.8)))
                  for t in np.linspace(0, 2 * np.pi, 90)]
    sumbu = dict(backgroundcolor=PANEL, gridcolor=GRID, color=STEEL)
    fig.update_layout(
        scene=dict(xaxis=dict(title="PC1", **sumbu), yaxis=dict(title="PC2", **sumbu),
                   zaxis=dict(title="PC3", **sumbu), camera_eye=dict(x=1.7, y=0, z=.8)),
        legend=dict(orientation="h", y=0, itemsizing="constant"),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0, y=1.06, xanchor="left",
                          bgcolor="#181C24", font=dict(color="#F2F4F8"), buttons=[
            dict(label="▶ Putar", method="animate", args=[None, dict(
                frame=dict(duration=80, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
            dict(label="⏸ Jeda", method="animate", args=[[None], dict(
                frame=dict(duration=0, redraw=False), mode="immediate")])])])
    grafik(fig, 620)
    bagian("Model final", "K-Means dengan K = 4")
    insight("final")


# ================================================================ PROFIL SEGMEN
def hal_segmen():
    st.header("Profil segmen")
    st.markdown("Karakteristik tiap cluster: skala asli, profil relatif (z-score), dan fitur pembeda.")
    bagian("Ukuran", "Jumlah nasabah per segmen")
    a, b = st.columns([2, 3])
    with a:
        fig = go.Figure(go.Pie(labels=urutan, values=[jumlah[s] for s in urutan], hole=.66, sort=False,
                               marker=dict(colors=[warna[s] for s in urutan], line=dict(color=PANEL, width=3))))
        fig.add_annotation(text=f"<b>{ribuan(len(df))}</b><br>nasabah", showarrow=False, font_size=18,
                           font_color="#F2F4F8")
        fig.update_layout(legend=dict(orientation="h", y=-.05))
        grafik(fig, 400)
    with b:
        uk = df["CLUSTER"].value_counts().sort_index()
        tabel(pd.DataFrame({"Cluster": uk.index, "Segmen": [M["nama"][c] for c in uk.index],
                            "Jumlah": uk.values, "Persen": (uk.values / len(df) * 100).round(1)}), hide_index=True)
        bagian("Penamaan", "Aturan dari median tiap cluster")
        tabel(pd.DataFrame([
            ("Pengguna Pasif", "Frekuensi belanja < 0,3 dan frekuensi cash advance < 0,05"),
            ("Pengguna Cash Advance", "Frekuensi belanja < 0,3 dan frekuensi cash advance ≥ 0,1"),
            ("Transactor", "Pelunasan penuh ≥ 0,3"),
            ("Revolver Pembelian", "Selain kondisi di atas"),
        ], columns=["Segmen", "Aturan"]), hide_index=True)
    insight("penamaan")

    nama_kolom = {c: f"C{c} · {M['nama'][c]}" for c in sorted(M["nama"])}
    bagian("Skala asli", "Profil median dan rata-rata")
    median = df.groupby("CLUSTER")[KOLOM_PROFIL].median()
    t1, t2, t3 = st.tabs(["Perbandingan visual", "Tabel median", "Tabel rata-rata"])
    with t1:
        pilih = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY", "CREDIT_UTIL",
                 "PRC_FULL_PAYMENT", "INST_SHARE", "CREDIT_LIMIT"]
        fig = make_subplots(rows=2, cols=4, subplot_titles=pilih, vertical_spacing=.14, horizontal_spacing=.06)
        for i, k in enumerate(pilih):
            nilai = df.groupby("SEGMEN")[k].median().loc[urutan]
            fig.add_trace(go.Bar(x=urutan, y=nilai, marker_color=[warna[s] for s in urutan], text=nilai,
                                 texttemplate="%{y:,.2f}" if nilai.max() <= 2 else "%{y:,.0f}",
                                 textposition="outside", cliponaxis=False,
                                 hovertemplate="%{x}: %{y:,.2f}<extra></extra>"), i // 4 + 1, i % 4 + 1)
            fig.update_yaxes(range=[0, max(nilai.max(), .01) * 1.2], row=i // 4 + 1, col=i % 4 + 1)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(showticklabels=False)
        fig.update_annotations(font_size=11)
        grafik(fig, 520)
        st.markdown(" &nbsp; ".join(f"<span style='color:{warna[s]}'>●</span> {s}" for s in urutan),
                    unsafe_allow_html=True)
    with t2:
        tabel(median.T.rename(columns=nama_kolom).round(2), height=495)
    with t3:
        tabel(df.groupby("CLUSTER")[KOLOM_PROFIL].mean().T.rename(columns=nama_kolom).round(2), height=495)
    insight("profil")

    bagian("Profil relatif", "Rata-rata z-score (merah di atas rata-rata, biru di bawah)")
    zz = pd.DataFrame(Z, columns=FITUR_FINAL, index=df.index).groupby(df["SEGMEN"]).mean().loc[urutan]
    peta_panas(zz, 470)
    s = st.segmented_control("Sidik jari segmen", urutan, default=urutan[0]) or urutan[0]
    fig = go.Figure(go.Scatterpolar(r=list(zz.loc[s]) + [zz.loc[s].iloc[0]], theta=FITUR_FINAL + FITUR_FINAL[:1],
                                    fill="toself", line=dict(color=warna[s], width=2), name=s))
    fig.add_scatterpolar(r=[0] * 12, theta=FITUR_FINAL + FITUR_FINAL[:1], mode="lines",
                         line=dict(color=SILVER, dash="dot"), name="Rata-rata seluruh nasabah")
    fig.update_layout(polar=dict(bgcolor=PANEL, radialaxis=dict(range=[-2.5, 1.6], gridcolor=GRID),
                                 angularaxis=dict(gridcolor=GRID)), legend=dict(orientation="h", y=-.12))
    grafik(fig, 500)
    insight("zscore")

    bagian("Decision tree", "Fitur yang paling membedakan segmen")
    X = pd.DataFrame(Z, columns=FITUR_FINAL)
    Xtr, Xte, ytr, yte = train_test_split(X, df["CLUSTER"].values, test_size=.2,
                                          stratify=df["CLUSTER"].values, random_state=42)
    pohon = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
    a, b = st.columns(2)
    a.metric("Akurasi data latih", f"{accuracy_score(ytr, pohon.predict(Xtr)):.3f}")
    b.metric("Akurasi data uji", f"{accuracy_score(yte, pohon.predict(Xte)):.3f}")
    imp = pd.Series(pohon.feature_importances_, index=FITUR_FINAL)
    imp = imp[imp > 0].sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h", text_auto=".3f", color_discrete_sequence=[ACCENT],
                 labels={"x": "Importance", "y": ""})
    grafik(fig, 340)
    insight("pohon")

    bagian("Kontribusi", "Peran tiap segmen dalam portofolio (%)")
    kol = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS", "CREDIT_LIMIT"]
    kontribusi = (df.groupby("SEGMEN")[kol].sum() / df[kol].sum() * 100).loc[urutan]
    kontribusi.insert(0, "persen_nasabah", jumlah.loc[urutan] / len(df) * 100)
    panjang = kontribusi.reset_index().melt("SEGMEN")
    fig = px.bar(panjang, x="variable", y="value", color="SEGMEN", barmode="group", text_auto=".0f",
                 color_discrete_map=warna, labels={"variable": "", "value": "Persen terhadap total"})
    fig.update_layout(legend=dict(orientation="h", y=1.14))
    grafik(fig, 440)
    tabel(kontribusi.round(1))
    insight("kontribusi")


# ================================================================ DIREKTORI & SKRINING
def hal_nasabah():
    st.header("Direktori dan skrining nasabah")
    a, b = st.columns([3, 1])
    pilih = a.multiselect("Segmen", urutan, default=urutan)
    cari = b.text_input("Cari CUST_ID", placeholder="C10001")
    hasil = df[df["SEGMEN"].isin(pilih)]
    if cari:
        hasil = hasil[hasil.index.str.contains(cari.strip(), case=False, regex=False)]
    st.caption(f"{ribuan(len(hasil))} nasabah cocok")
    tabel(hasil[["SEGMEN", "BALANCE", "CREDIT_LIMIT", "CREDIT_UTIL", "PURCHASES", "CASH_ADVANCE",
                 "PAYMENTS", "PRC_FULL_PAYMENT"]].round(2), height=380)

    bagian("Skrining", "Petakan nasabah baru ke segmen")
    with st.form("skrining"):
        a, b, c = st.columns(3)
        saldo = a.number_input("Saldo (BALANCE)", 0.0, value=1500.0, step=100.0)
        limit = a.number_input("Limit kredit", 50.0, value=3000.0, step=500.0)
        bayar = a.number_input("Total pembayaran", 0.0, value=850.0, step=100.0)
        belanja = b.number_input("Total belanja", 0.0, value=500.0, step=100.0)
        cicil = b.number_input("Belanja secara cicilan", 0.0, value=100.0, step=100.0)
        trx = b.number_input("Jumlah transaksi belanja", 0, value=8)
        tunai = b.number_input("Total cash advance", 0.0, value=0.0, step=100.0)
        f_saldo = c.slider("Frekuensi saldo berubah", 0.0, 1.0, 1.0)
        f_beli = c.slider("Frekuensi belanja", 0.0, 1.0, .5)
        f_tunai = c.slider("Frekuensi cash advance", 0.0, 1.0, 0.0)
        lunas = c.slider("Proporsi lunas penuh", 0.0, 1.0, 0.0)
        kirim = st.form_submit_button("Petakan segmen", type="primary")
    if kirim:
        if cicil > belanja:
            st.error("Belanja cicilan tidak boleh melebihi total belanja.")
        elif (belanja > 0) != (trx > 0):
            st.error("Total belanja dan jumlah transaksi harus sama-sama nol atau sama-sama terisi.")
        else:
            baru = pd.DataFrame([{
                "BALANCE": saldo, "BALANCE_FREQUENCY": f_saldo, "CREDIT_LIMIT": limit,
                "PURCHASES_FREQUENCY": f_beli, "CASH_ADVANCE_FREQUENCY": f_tunai,
                "PRC_FULL_PAYMENT": lunas, "CREDIT_UTIL": saldo / limit, "PAYMENT_RATIO": bayar / (saldo + 1),
                "CASH_SHARE": tunai / (tunai + belanja) if tunai + belanja else 0,
                "INST_SHARE": cicil / belanja if belanja else 0,
                "AVG_TICKET": belanja / trx if trx else 0}])[FITUR_FINAL]
            s = M["nama"][int(M["km"].predict(M["scaler"].transform(np.log1p(baru)))[0])]
            st.success(f"**{s}**. {SEGMEN[s]['ciri']}\n\nSaran: {SEGMEN[s]['aksi']}")
            st.caption("Indikatif saja: dataset tidak memiliki label gagal bayar.")


# ================================================================ KESIMPULAN
def hal_kesimpulan():
    st.header("Kesimpulan")
    insight("kesimpulan")
    bagian("Strategi", "Rekomendasi per segmen")
    for kolom, s in zip(st.columns(len(urutan)), urutan):
        kolom.markdown(
            f"<div class='ins' style='border-left-color:{warna[s]};min-height:230px;padding:16px'><b>{s}</b>"
            f"<h2 style='margin:0'>{jumlah[s] / len(df):.1%}</h2><p>{SEGMEN[s]['aksi']}</p></div>",
            unsafe_allow_html=True)
    bagian("Ekspor", "Unduh data")
    a, b = st.columns(2)
    jenis = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    a.download_button("⬇ Dataset bersih (.xlsx)", ke_excel(M["bersih"]), "dataset_bersih_credit_card.xlsx", jenis)
    b.download_button("⬇ Hasil segmentasi (.xlsx)", ke_excel(df), "hasil_segmentasi_credit_card.xlsx", jenis)


HALAMAN = [
    st.Page(hal_beranda, title="Beranda", default=True),
    st.Page(hal_data, title="Data", url_path="data"),
    st.Page(hal_eda, title="Eksplorasi", url_path="eksplorasi"),
    st.Page(hal_fitur, title="Fitur & PCA", url_path="fitur"),
    st.Page(hal_model, title="Klaster & Model", url_path="model"),
    st.Page(hal_segmen, title="Profil Segmen", url_path="segmen"),
    st.Page(hal_nasabah, title="Nasabah", url_path="nasabah"),
    st.Page(hal_kesimpulan, title="Kesimpulan", url_path="kesimpulan"),
]
st.navigation(HALAMAN, position="top").run()
```[cite: 1]
