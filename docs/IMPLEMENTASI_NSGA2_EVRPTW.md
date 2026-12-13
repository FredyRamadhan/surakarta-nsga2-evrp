# Implementasi *Glass-Box* NSGA-II untuk EVRPTW Ride-Sharing Motor Listrik Surakarta

**Laporan metodologi, arsitektur perangkat lunak, dan verifikasi eksperimental**

| | |
|---|---|
| **Sistem** | Optimasi bi-objektif *Electric Vehicle Routing Problem with Time Windows* (EVRPTW) untuk satu pengemudi motor listrik *ride-sharing* di Surakarta |
| **Algoritma** | NSGA-II (*Non-dominated Sorting Genetic Algorithm II*, Deb et al., 2002) |
| **Repositori** | `nsga2-surakarta-evrp` |
| **Modul inti** | `config.py`, `data/loader.py`, `core/simulator.py`, `core/problem.py`, `core/nsga2_tracer.py`, `core/optimizer.py` |
| **Visualisasi** | `viz/algorithm_explainer.py`, `viz/evolution_plots.py`, `viz/chromosome_plots.py`, `viz/telemetry_plots.py`, `viz/map_view.py` |
| **Antarmuka** | `app.py` (Streamlit, 5 tab) |
| **Notebook** | `notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb` (8 bagian, 21 sel kode) |
| **Artefak** | `hasil/gambar01`–`gambar11`, `hasil/T01`–`T10`, `hasil_nsga2_evrptw.zip` |
| **Benih acak** | `seed = 42` (deterministik) |

---

## Daftar Isi

1. [Latar Belakang dan Formulasi Matematis](#1-latar-belakang-dan-formulasi-matematis)
2. [Arsitektur Representasi Kromosom dan Algoritma *Decoding*](#2-arsitektur-representasi-kromosom-dan-algoritma-decoding)
3. [Implementasi Langkah-demi-Langkah NSGA-II](#3-implementasi-langkah-demi-langkah-nsga-ii)
4. [Protokol Validasi dan Verifikasi Deterministik](#4-protokol-validasi-dan-verifikasi-deterministik)
5. [Analisis Solusi Pareto dan Implikasi Operasional](#5-analisis-solusi-pareto-dan-implikasi-operasional)
6. [Panduan Menjalankan Aplikasi dan Reproduksi Eksperimen](#6-panduan-menjalankan-aplikasi-dan-reproduksi-eksperimen)
7. [Lampiran](#7-lampiran)

---

## 1. Latar Belakang dan Formulasi Matematis

### 1.1 Konteks operasional

Seorang pengemudi ojek *online* berbasis motor listrik di Surakarta bekerja dalam satu shift 16 jam, pukul **06.00–22.00** (menit 360–1320). Motor yang digunakan memiliki baterai kecil berkapasitas **2,0 kWh** dengan konsumsi rata-rata **0,032 kWh/km**. Karakteristik ini menciptakan dua tekanan yang berlawanan:

1. **Tekanan pendapatan.** Semakin banyak order GoJek/Grab yang diterima dan dilayani, semakin tinggi pendapatan kotor. Namun setiap order menambah kilometer, waktu, dan konsumsi energi.
2. **Tekanan energi.** Baterai yang kecil memaksa pengemudi mengisi daya di SPKLU (*Stasiun Pengisian Kendaraan Listrik Umum*). Detour ke SPKLU menambah jarak, waktu mengantre, dan biaya listrik, sehingga pendapatan bersih menurun.

Keputusan pengemudi bukan sekadar "rute mana yang terpendek", melainkan **kombinasi order mana yang diterima, dalam urutan apa, dan kapan mengisi daya**. Karena tidak ada satu skor tunggal yang mampu mewakili preferensi semua pengemudi, masalah ini dirumuskan sebagai **optimasi bi-objektif** dan diselesaikan dengan NSGA-II. Algoritma menghasilkan **himpunan solusi Pareto-optimal** yang dapat dipilih sesuai konteks operasional.

### 1.2 Asumsi model

- Satu pengemudi, satu motor, satu depot (lokasi awal dan akhir shift).
- Order bersifat *pre-assigned*: himpunan order dan jendela waktunya sudah diketahui sebelum shift dimulai; masalah bersifat *offline deterministic*.
- Kecepatan rata-rata konstan 30 km/jam; jarak jalan nyata didekati dengan Haversine × faktor jalan 1,35.
- Pengisian daya mengikuti daya SPKLU; waktu antre model konstan 6 menit ditambah waktu pengisian.
- Tidak ada *traffic stochasticity*, pembatalan order, atau perpindahan pengemudi.
- Energi dihitung dari jarak tempuh (deadhead, trip berbayar, dan detour SPKLU); energi aksesori diabaikan.

### 1.3 Himpunan, parameter, dan variabel keputusan

**Himpunan**

| Simbol | Arti |
|---|---|
| $\mathcal{O}=\{1,\dots,N\}$ | himpunan order, $N=28$ |
| $\mathcal{S}=\{1,\dots,M\}$ | himpunan SPKLU, $M=25$ |
| $0$ | depot (titik awal dan akhir) |
| $\mathcal{A}$ | himpunan busur perjalanan yang dilayani |

**Parameter**

| Simbol | Nilai | Arti |
|---|---:|---|
| $B$ | 2,0 kWh | kapasitas baterai |
| $\kappa$ | 0,032 kWh/km | konsumsi energi per km |
| $SOC_0$ | 1,00 | SoC awal |
| $SOC_{\min}$ | 0,10 | *safety buffer* |
| $v$ | 30 km/jam | kecepatan rata-rata |
| $\rho$ | 1,35 | faktor jalan |
| $\phi$ | 0,20 | biaya platform |
| $c_e$ | 2.466 IDR/kWh | tarif listrik |
| $c_\tau$ | 300 IDR/menit | biaya peluang waktu |
| $[H_s,H_e]$ | [360, 1320] menit | jendela shift |
| $[e_i,\ell_i]$ | per order | jendela waktu penjemputan |
| $\tau_q$ | 6 menit | waktu antre SPKLU |

**Variabel keputusan**

Kromosom $\mathbf{x}\in\mathbb{R}^{N+3}$:

$$
\mathbf{x}=\big(x_0,\dots,x_{N-1},\,x_N,\,x_{N+1},\,x_{N+2}\big),
$$

dengan

$$
\begin{aligned}
x_i&\in[0,1], && i=0,\dots,N-1 &&\text{(kunci prioritas order)},\\
x_N&\in[0{,}20,\,0{,}85], && &&\text{(accept\_cutoff)},\\
x_{N+1}&\in[0{,}15,\,0{,}45], && &&\text{(\(\theta_{\text{low}}\))},\\
x_{N+2}&\in[0{,}60,\,1{,}00], && &&\text{(\(\theta_{\text{target}}\))}.
\end{aligned}
$$

Order $i$ diterima jika dan hanya jika $x_i\ge x_N$. Order yang diterima diurutkan menaik berdasarkan $x_i$: semakin kecil kunci, semakin awal order dilayani. Pengisian daya dimulai ketika $SOC\le\theta_{\text{low}}$ dan dihentikan ketika $SOC\ge\theta_{\text{target}}$.

### 1.4 Fungsi objektif

Kedua objektif **diminimalkan** oleh NSGA-II.

**Energi total (kWh):**

$$
Z_1(\mathbf{x})=\sum_{(i,j)\in\mathcal{A}}\kappa\,d_{ij}\,y_{ij},
$$

dengan $y_{ij}\in\{0,1\}$ menandai busur yang ditempuh. Energi mencakup *deadhead* menuju titik jemput, trip berbayar, dan detour ke SPKLU.

**Pendapatan bersih (IDR):**

$$
Z_2(\mathbf{x})=
\sum_{i\in\mathcal{O}_{\text{served}}}\big(1-\phi\big)f_i
-\sum_{k\in\mathcal{K}}c_e\,E_k^{\text{charge}}
-\sum_{k\in\mathcal{K}}c_\tau\,\tau_k^{\text{charge}},
$$

dengan $\mathcal{O}_{\text{served}}$ order yang berhasil dilayani, $f_i$ tarif kotor order, $E_k^{\text{charge}}$ energi yang dibeli pada kunjungan SPKLU ke-$k$, dan $\tau_k^{\text{charge}}$ waktu total kunjungan (antre + pengisian). NSGA-II menerima vektor objektif:

$$
\mathbf{F}(\mathbf{x})=\big(Z_1(\mathbf{x}),\;-Z_2(\mathbf{x})\big).
$$

### 1.5 Dinamika baterai dan kendala

**Transisi SoC saat mengemudi:**

$$
SOC_{k+1}=SOC_k-\frac{\kappa\,d_k}{B}.
$$

**Transisi SoC saat mengisi daya:**

$$
SOC_{k+1}=SOC_k+\frac{P_s\,\Delta t_k}{B},
$$

dengan $P_s$ daya SPKLU (kW) dan $\Delta t_k$ durasi pengisian (jam).

**Kendala:**

$$
\begin{aligned}
&SOC_k\ge SOC_{\min} &&\forall k &&\text{(keamanan baterai)},\\
&a_i\le \ell_i &&\forall i\in\mathcal{O}_{\text{served}} &&\text{(jendela waktu)},\\
&t_{\text{end}}\le H_e && &&\text{(shift selesai tepat waktu)},\\
&x_j\in[x_L,x_U] &&\forall j &&\text{(batas gen)}.
\end{aligned}
$$

Karena NSGA-II tidak menangani kendala secara langsung di sini, pelanggaran berat dikenai **penalti**:

$$
\mathbf{F}_{\text{penalty}}=(999\text{ kWh},\;-999.999\text{ IDR}).
$$

Penalti ini selalu terdominasi oleh solusi layak mana pun, sehingga individu yang tidak melayani satu order pun perlahan tersingkir.

### 1.6 Normalisasi dan titik referensi *hypervolume*

*Hypervolume* dihitung terhadap titik referensi:

$$
\mathbf{r}=\Big(\max\big(24,\;40B\big),\;50.000\Big).
$$

Untuk $B=2{,}0$ kWh, $\mathbf{r}=(80\text{ kWh},\;50.000)$ pada skala objektif $[Z_1,-Z_2]$. Baris penalti ($Z_1\ge900$ atau $-Z_2\ge900.000$) dikeluarkan sebelum HV dihitung agar tidak mendistorsi metrik.

### 1.7 Skenario eksperimen

| Komponen | Nilai |
|---|---|
| Order | 28 order sintetis deterministik dengan puncak permintaan pagi, siang, dan sore |
| SPKLU | 25 stasiun dari `data/spklu_stations.csv` (fallback 4 stasiun bila CSV tidak tersedia) |
| Populasi | 100 individu |
| Generasi | 150 |
| Crossover | SBX, $P_c=0{,}90$, $\eta_c=15$ |
| Mutasi | Polynomial Mutation, $p_m=1/(N+3)$, $\eta_m=20$ |
| Seleksi induk | Turnamen biner dengan *crowded-comparison* |
| Seleksi lingkungan | Elitisme $R_t=P_t\cup Q_t$, NDS, *crowding distance* |
| Benih | 42 |
| Waktu optimasi | ± 8,8 detik (satu run penuh, CPU) |

---

## 2. Arsitektur Representasi Kromosom dan Algoritma *Decoding*

### 2.1 Peta modul

```mermaid
flowchart LR
    CFG[config.py<br/>SimConfig] --> LOAD[data/loader.py<br/>stations · orders · matrices]
    LOAD --> SIM[core/simulator.py<br/>decode_and_simulate]
    CFG --> PROB[core/problem.py<br/>EVRPTWProblem]
    LOAD --> PROB
    SIM --> PROB
    PROB --> OPT[core/optimizer.py<br/>run_nsga2]
    TRACE[core/nsga2_tracer.py<br/>NDS · crowding · SBX/PM trace · knee] --> OPT
    OPT --> APP[app.py<br/>5 tab Streamlit]
    OPT --> NB[notebooks/...ipynb<br/>8 bagian]
    OPT --> VIZ[viz/algorithm_explainer.py<br/>matplotlib + plotly]
    VIZ --> APP
    VIZ --> NB
    OPT --> DOC[docs/IMPLEMENTASI_NSGA2_EVRPTW.md]
```

Pemisahan tanggung jawab:

- **`config.py`** menyimpan seluruh parameter deterministik dalam `SimConfig`.
- **`data/loader.py`** memuat SPKLU, membangkitkan order sintetis, dan membangun matriks jarak/waktu.
- **`core/simulator.py`** adalah *decoder* murni: kromosom → jadwal shift + dua objektif.
- **`core/problem.py`** membungkus *decoder* sebagai `ElementwiseProblem` pymoo dengan batas gen yang benar.
- **`core/nsga2_tracer.py`** menyediakan implementasi referensi NDS, *crowding distance*, jejak SBX/PM, dan *knee point*.
- **`core/optimizer.py`** menjalankan NSGA-II dan merekam seluruh mekanika generasi.
- **`viz/algorithm_explainer.py`** mengubah rekaman menjadi gambar publikasi (matplotlib) dan interaktif (plotly).
- **`app.py`** menyajikan penjelasan langkah-demi-langkah dan analisis operasional.
- **Notebook** menyajikan laporan akademik lengkap dengan validasi otomatis dan ekspor artefak.

### 2.2 Kromosom *random-key*

Kromosom **tidak** menyimpan rute secara eksplisit. Ia menyimpan *random key* yang berfungsi sebagai skor prioritas. Keuntungannya:

1. **Selalu valid secara struktural.** Setiap vektor dalam batas menghasilkan urutan order yang terdefinisi; tidak ada risiko siklus atau duplikasi simpul seperti pada representasi permutasi.
2. **Crossover dan mutasi sederhana.** SBX dan PM bekerja per gen tanpa operator perbaikan khusus.
3. **Fleksibel terhadap jumlah order.** Menambah order hanya memperpanjang vektor.

Namun, representasi ini menciptakan **banyak-ke-satu** (*many-to-one*): beberapa kromosom dapat menghasilkan urutan order yang sama. Hal ini tidak berbahaya, tetapi mengurangi keragaman efektif dan menjadi salah satu alasan mengapa *crowding distance* penting.

### 2.3 Semantik gen kebijakan

| Gen | Rentang | Peran operasional | Perilaku ekstrem |
|---|---|---|---|
| `accept_cutoff` | [0,20; 0,85] | Ambang penerimaan order | Rendah → agresif, banyak order; tinggi → selektif, sedikit order |
| `theta_low` | [0,15; 0,45] | Mulai mencari SPKLU saat SoC turun | Rendah → menunda pengisian, risiko kehabisan daya; tinggi → sering mengisi daya |
| `theta_target` | [0,60; 1,00] | Target SoC setelah mengisi daya | Rendah → pengisian singkat; tinggi → pengisian lama, jangkauan jauh |

*Decoder* menegakkan $ \theta_{\text{target}}\ge\theta_{\text{low}}+0{,}15$ agar target selalu bermakna. Jika pengguna memilih kombinasi yang melanggar, nilai target dinaikkan secara otomatis.

### 2.4 Pseudocode *decoder*

```text
ALGORITMA DecodeAndSimulate(x, orders, stations, D, T, config)
INPUT  x ∈ R^(N+3), himpunan order, SPKLU, matriks jarak D, waktu T
OUTPUT SimulationResult (Z1, Z2, events)

1.  prioritaskan ← clip(x[0:N], 0, 1)
2.  cutoff       ← clip(x[N],   0.20, 0.85)
3.  θ_low        ← clip(x[N+1], 0.15, 0.45)
4.  θ_target     ← clip(x[N+2], 0.60, 1.00)
5.  θ_target     ← max(θ_target, θ_low + 0.15)
6.  diterima     ← {i : prioritaskan[i] ≥ cutoff}
7.  urutan       ← sort(diterima, key=prioritaskan[i])
8.  waktu ← H_s ; posisi ← depot ; soc ← SOC_0
9.  energi ← 0 ; pendapatan ← 0 ; event ← []
10. untuk setiap i ∈ urutan:
11.     jika soc setelah deadhead + trip < SOC_min:
12.         pilih SPKLU s terdekat yang layak
13.         catat event CHARGE(s, θ_target)
14.         energi ← energi + (θ_target − soc) · B
15.         pendapatan ← pendapatan − c_e · energi_isi − c_τ · waktu_isi
16.         soc ← θ_target ; posisi ← s
17.     catat DEADHEAD(posisi → pickup_i)
18.     soc ← soc − κ · d(posisi, pickup_i) / B
19.     tunggu hingga max(waktu, e_i)
20.     catat PICKUP, DROPOFF ; perbarui energi, pendapatan, soc
21.     posisi ← dropoff_i
22. jika tidak ada order dilayani: kembalikan penalti (999, −999999)
23. catat END ; kembalikan (energi, pendapatan, event)
```

### 2.5 Kompleksitas *decoding*

Untuk setiap kromosom:

- Penyaringan dan pengurutan order: $O(N\log N)$.
- Iterasi order: $O(N)$.
- Pencarian SPKLU: $O(M)$ per kebutuhan pengisian; jumlah pengisian dibatasi oleh kapasitas baterai dan durasi shift, sehingga dalam praktik $O(NM)$ dengan $M=25$.
- Total per evaluasi: **$O(N\log N + NM)$**, dan karena $M$ konstan, secara asimtotik **$O(N\log N)$**.

Dengan $N=28$, satu evaluasi membutuhkan waktu di bawah 1 ms pada CPU biasa. Inilah yang membuat populasi 100 × 150 generasi (15.000 evaluasi) selesai dalam hitungan detik.

### 2.6 Determinisme dan batas

*Decoder* tidak menggunakan RNG. Satu kromosom selalu menghasilkan satu jadwal. Namun, terdapat beberapa perilaku batas yang perlu dipahami:

- Jika tidak ada order yang lolos `accept_cutoff`, hasilnya adalah penalti.
- Jika order lolos tetapi tidak ada yang dapat dilayani karena waktu/baterai, hasilnya juga penalti.
- Jika `theta_target` terlalu rendah, *decoder* menaikkannya agar tetap di atas `theta_low + 0,15`.
- Pemilihan SPKLU menggunakan kriteria deterministik (jarak/waktu terbaik), bukan acak.

### 2.7 Contoh kromosom mainan (verifikasi hitung tangan)

Untuk membuktikan *decoder* benar, digunakan satu order dengan matriks jarak 4 simpul:

$$
D=\begin{pmatrix}
0&3&6&1\\
3&0&3&2\\
6&3&0&4\\
1&2&4&0
\end{pmatrix}.
$$

Dengan $B=2{,}0$ kWh, $\kappa=0{,}032$ kWh/km, kromosom $(0{,}9,\,0{,}5,\,0{,}3,\,0{,}8)$:

- Deadhead 3 km → 0,096 kWh; SoC 1,000 → 0,952.
- Trip berbayar 3 km → 0,096 kWh; SoC 0,952 → 0,904.
- $Z_1=0{,}192$ kWh.
- $Z_2=20.000\times(1-0{,}20)=16.000$ IDR.
- Idle $=(400-366)+(1320-407{,}5)=946{,}5$ menit.

Nilai ini diverifikasi otomatis di notebook (`VALIDASI` baris 1) dan di `tests/test_nsga2_core.py`.

---

## 3. Implementasi Langkah-demi-Langkah NSGA-II

### 3.1 Pembangkitan populasi awal $P_0$

Populasi awal dibangkitkan seragam dalam batas:

$$
x_i^{(0)}\sim\mathcal{U}\big(x_{L,i},\,x_{U,i}\big),\qquad i=0,\dots,N+2.
$$

pymoo menggunakan `FloatRandomSampling` dengan batas dari `EVRPTWProblem.xl` dan `xu`. Populasi awal berukuran $N_{\text{pop}}=100$. Pada tahap ini belum ada tekanan seleksi; sebaran di ruang objektif lebar dan mencakup solusi penalti. Gambar `gambar04_populasi_awal_p0.png` menampilkan matriks gen dan sebaran objektif $P_0$.

### 3.2 Seleksi turnamen biner (*crowded-comparison*)

Untuk setiap pasangan induk, dua individu diambil acak. Pemenang ditentukan oleh:

$$
a\prec_n b \iff
\big(r_a<r_b\big)\;\lor\;
\big(r_a=r_b\land d_a>d_b\big),
$$

dengan $r$ peringkat *front* dan $d$ *crowding distance*. Jika keduanya seri, dipilih acak. Implementasi referensi:

```python
def crowded_tournament_pick(ranks, crowding, rng):
    a, b = rng.integers(0, len(ranks), size=2)
    if ranks[a] < ranks[b]: return a
    if ranks[b] < ranks[a]: return b
    if crowding[a] > crowding[b]: return a
    if crowding[b] > crowding[a]: return b
    return a if rng.random() < 0.5 else b
```

### 3.3 *Simulated Binary Crossover* (SBX)

Untuk setiap gen dengan peluang $P_c$ dan dua induk $p_1,p_2$:

$$
\beta_q=
\begin{cases}
(2u)^{1/(\eta_c+1)}, & u\le0{,}5,\\[2mm]
\left(\dfrac{1}{2(1-u)}\right)^{1/(\eta_c+1)}, & u>0{,}5,
\end{cases}
$$

$$
\begin{aligned}
c_1&=\tfrac12\big[(p_1+p_2)-\beta_q\,|p_2-p_1|\big],\\
c_2&=\tfrac12\big[(p_1+p_2)+\beta_q\,|p_2-p_1|\big].
\end{aligned}
$$

Nilai $u\sim\mathcal{U}(0,1)$ dibangkitkan per gen. Anak dipotong (*clipped*) ke batas $[x_L,x_U]$. Parameter $\eta_c=15$ menghasilkan anak yang umumnya dekat dengan induk, sehingga eksploitasi lokal kuat namun eksplorasi tetap terjadi.

### 3.4 *Polynomial Mutation* (PM)

Setiap gen bermutasi dengan peluang $p_m=1/(N+3)$. Untuk gen $x_j$ dengan batas $[x_L,x_U]$ dan lebar $\Delta=x_U-x_L$:

$$
\delta_q=
\begin{cases}
(2u)^{1/(\eta_m+1)}-1, & u\le0{,}5,\\[2mm]
1-\big[2(1-u)\big]^{1/(\eta_m+1)}, & u>0{,}5,
\end{cases}
$$

$$
x_j'=x_j+\delta_q\,\Delta.
$$

Parameter $\eta_m=20$ menghasilkan perturbasi halus. Karena $p_m=1/31\approx0{,}032$, rata-rata hanya satu gen yang termutasi per kromosom. Gambar `gambar05_reproduksi_sbx_pm.png` memperlihatkan delta gen per gen untuk satu jejak reproduksi nyata.

### 3.5 *Fast non-dominated sorting* — $O(MN^2)$

Untuk setiap solusi $p$:

- $n_p$ = jumlah solusi yang mendominasi $p$,
- $S_p$ = himpunan solusi yang didominasi $p$.

Pseudocode:

```text
ALGORITMA FastNonDominatedSort(F)
INPUT  F ∈ R^(n×M), semua objektif diminimalkan
OUTPUT daftar front F_1, F_2, ...

1. untuk setiap p: n_p ← 0 ; S_p ← ∅
2. untuk setiap pasangan (p,q):
3.     jika p mendominasi q: S_p ← S_p ∪ {q}
4.     selain itu jika q mendominasi p: n_p ← n_p + 1
5. F_1 ← {p : n_p = 0}
6. i ← 1
7. selama F_i tidak kosong:
8.     untuk setiap p ∈ F_i:
9.         untuk setiap q ∈ S_p:
10.            n_q ← n_q − 1
11.            jika n_q = 0: masukkan q ke F_(i+1)
12.    i ← i + 1
13. kembalikan F_1, F_2, ...
```

Implementasi vektor pada `core/nsga2_tracer.py` menggunakan matriks dominasi NumPy:

```python
no_worse = np.all(F[:, None, :] <= F[None, :, :], axis=2)
strictly_better = np.any(F[:, None, :] < F[None, :, :], axis=2)
dominates = no_worse & strictly_better
```

Hasilnya identik dengan `pymoo.util.nds.NonDominatedSorting` (diuji pada empat kasus, 0 perbedaan).

### 3.6 *Crowding distance* — $O(MN\log N)$

Untuk setiap *front*:

1. Inisialisasi $d_i=0$.
2. Untuk setiap objektif $m$:
   - Urutkan front menurut $f_m$.
   - Beri $d_{\text{first}}=d_{\text{last}}=\infty$.
   - Untuk solusi dalam: $d_i\leftarrow d_i+\dfrac{f_m(i+1)-f_m(i-1)}{f_m^{\max}-f_m^{\min}}$.
3. Bagi dengan jumlah objektif $M$ (konvensi pymoo).

> **Catatan implementasi.** Spesifikasi naratif menyebut "jumlah interval ternormalisasi". Implementasi `calculate_crowding_distance` membagi total dengan $M$ agar **identik dengan pymoo** (`calc_crowding_distance`). Untuk masalah bi-objektif, pembagian ini hanya menskalakan semua nilai dengan faktor 1/2; peringkat *crowding* tidak berubah, tetapi paritas numerik tercapai.

Jika suatu objektif konstan ($f_m^{\max}=f_m^{\min}$), kontribusinya nol; ini meniru perilaku normalisasi pymoo yang memetakan `NaN → 0`.

### 3.7 Elitisme dan seleksi lingkungan

```mermaid
flowchart TD
    P[P_t : 100 induk] --> M[Mating<br/>turnamen → SBX → PM]
    M --> Q[Q_t : 100 anak]
    P --> R[R_t = P_t ∪ Q_t<br/>200 kandidat]
    Q --> R
    R --> NDS[Fast non-dominated sorting<br/>F1, F2, F3, ...]
    NDS --> COPY[Salin front secara utuh<br/>hingga kuota 100]
    COPY --> CUT{Front batas<br/>melebihi kuota?}
    CUT -->|ya| CD[Urutkan crowding desc<br/>ambil sebagian]
    CUT -->|tidak| DONE[P_t+1 terbentuk]
    CD --> DONE
```

Prosedur:

1. Gabungkan $P_t$ dan $Q_t$ menjadi $R_t$ berukuran $2N_{\text{pop}}$.
2. Lakukan NDS pada $R_t$.
3. Salin $F_1,F_2,\dots$ ke $P_{t+1}$ selama total belum melebihi $N_{\text{pop}}$.
4. Front yang menyebabkan kuota terlampaui adalah **front batas**. Urutkan anggotanya menurun berdasarkan *crowding distance*; ambil sebanyak sisa kuota.
5. Individu di front setelah front batas selalu tereliminasi.

Mekanisme ini menjamin **elitisme**: solusi terbaik tidak pernah hilang, tetapi keragaman tetap dijaga melalui *crowding distance*.

### 3.8 *Glass-box tracer*

`core/nsga2_tracer.py` menyediakan dua struktur data utama.

**`ReproductionTrace`** — merekam satu event reproduksi:

```python
@dataclass
class ReproductionTrace:
    gen: int
    parent1_idx: int
    parent2_idx: int
    parent1_X: np.ndarray
    parent2_X: np.ndarray
    parent1_F: np.ndarray
    parent2_F: np.ndarray
    child1_crossover_X: np.ndarray
    child2_crossover_X: np.ndarray
    child1_mutated_X: np.ndarray
    child2_mutated_X: np.ndarray
    child1_F: np.ndarray
    child2_F: np.ndarray
    sbx_changed_mask: np.ndarray
    pm_changed_mask: np.ndarray
```

**`EnvironmentalSelectionSnapshot`** — merekam satu event seleksi lingkungan:

```python
@dataclass
class EnvironmentalSelectionSnapshot:
    gen: int
    P_X: np.ndarray          # (pop_size, N+3)
    P_F: np.ndarray          # (pop_size, 2)
    Q_X: np.ndarray
    Q_F: np.ndarray
    R_X: np.ndarray          # (2*pop_size, N+3)
    R_F: np.ndarray          # (2*pop_size, 2)
    R_origin: np.ndarray     # "Parent (P_t)" / "Offspring (Q_t)"
    R_ranks: np.ndarray      # 0 = F1, 1 = F2, ...
    R_crowding: np.ndarray
    survived_mask: np.ndarray
    boundary_front_rank: int
    hypervolume: float
```

**Cara kerja tracer.** pymoo menimpa `algorithm.pop` dengan $P_{t+1}$ di dalam `_advance`. Untuk menangkap $P_t$ dan $Q_t$ sebelum penimpaan, dibuat subkelas:

```python
class TracingNSGA2(NSGA2):
    def _advance(self, infills=None, **kwargs):
        self.trace_P = self.pop
        self.trace_Q = infills
        super()._advance(infills=infills, **kwargs)
```

`HistoryCallback.notify()` kemudian:

1. Menyimpan `GenerationSnapshot` dari `algorithm.pop` (yaitu $P_{t+1}$).
2. Membangun `EnvironmentalSelectionSnapshot` dari `trace_P`, `trace_Q`, dan populasi hasil seleksi.
3. Memilih satu pasangan induk melalui turnamen, menjalankan `trace_sbx_and_pm`, mengevaluasi kedua anak dengan `problem.evaluate`, dan menyimpan `ReproductionTrace`.

Tracer **tidak mengubah lintasan optimasi**. Ia hanya membaca keadaan dan mengevaluasi dua anak tambahan per generasi. Hasil uji determinisme membuktikan bahwa populasi dan *front* identik dengan/tanpa pencatatan.

### 3.9 *Hypervolume*

Hypervolume mengukur luas daerah objektif yang didominasi *front* pertama terhadap titik referensi $\mathbf{r}$:

$$
HV=\Lambda\left(\bigcup_{\mathbf{f}\in F_1}\big[\mathbf{f},\mathbf{r}\big]\right).
$$

Nilai HV dihitung dengan `pymoo.indicators.hv.HV`. HV yang naik menandakan perbaikan kualitas *front*. Gambar `gambar08_kurva_konvergensi_hv.png` menunjukkan kurva HV dan kardinalitas $|F_1|$.

### 3.10 API `run_nsga2`

```python
history, selection_snapshots, reproduction_traces, pareto_X, pareto_F = run_nsga2(
    config, stations_df, orders_df, dist_matrix, time_matrix, trace_every=1
)
```

| Keluaran | Tipe | Isi |
|---|---|---|
| `history` | `list[GenerationSnapshot]` | populasi $P_{t+1}$ per generasi |
| `selection_snapshots` | `list[EnvironmentalSelectionSnapshot]` | $P_t$, $Q_t$, $R_t$, front, crowding, survival |
| `reproduction_traces` | `list[ReproductionTrace]` | satu pasangan induk dan anaknya per generasi |
| `pareto_X` | `ndarray (P, N+3)` | kromosom solusi non-dominated final |
| `pareto_F` | `ndarray (P, 2)` | objektif $[Z_1,\,-Z_2]$, diurutkan pendapatan menurun |

`trace_every` dapat dinaikkan untuk mempercepat run besar; secara default setiap generasi direkam.

### 3.11 Kompleksitas keseluruhan

| Tahap | Kompleksitas per generasi |
|---|---|
| Evaluasi populasi | $O(N_{\text{pop}}\cdot N\log N)$ |
| NDS pada $R_t$ | $O\big(M(2N_{\text{pop}})^2\big)$ |
| *Crowding distance* | $O\big(M(2N_{\text{pop}})\log(2N_{\text{pop}})\big)$ |
| Turnamen + SBX + PM | $O(N_{\text{pop}}\cdot(N+3))$ |
| Tracer | $O\big(M(2N_{\text{pop}})^2\big)$ + 2 evaluasi |

Dengan $N_{\text{pop}}=100$, $M=2$, $N=28$, satu generasi membutuhkan waktu puluhan milidetik; total 150 generasi ± 8,8 detik.

---

## 4. Protokol Validasi dan Verifikasi Deterministik

### 4.1 Unit test

Berkas `tests/test_nsga2_core.py` berisi 9 pengujian:

```bash
source venv/bin/activate
pytest -q
```

Hasil:

```text
.........                                                                [100%]
9 passed in ~1.1s
```

Cakupan:

1. Decoding kromosom mainan dan kesesuaian hitung tangan.
2. Paritas `fast_non_dominated_sort` dengan pymoo pada empat kasus.
3. Paritas `calculate_crowding_distance` dengan pymoo.
4. Paritas *crowding* per front.
5. Determinisme dan batas SBX/PM.
6. *Knee point* adalah anggota front dan bukan ekstrem.
7. `run_nsga2` mengembalikan lima keluaran lengkap.
8. Determinisme dua run dengan seed sama.
9. Kelayakan solusi Pareto dan non-dominasi timbal balik.

### 4.2 Paritas dengan `pymoo`

| Pemeriksaan | Referensi pymoo | Hasil |
|---|---|---|
| *Fast non-dominated sorting* | `NonDominatedSorting().do(F)` | 0 perbedaan partisi pada 4 kasus |
| *Crowding distance* | `calc_crowding_distance(F)` | 0 front berbeda; selisih maksimum $1{,}11\times10^{-16}$ |
| Determinisme | dua eksekusi `seed=42` | `pareto_F`, `pareto_X`, `R_F`, `survived_mask` identik bit-per-bit |

Catatan: pymoo versi 0.6.2 dapat memakai `moocore.pareto_rank` untuk NDS. Karena itu pengujian membandingkan **partisi front sebagai himpunan** dan **peringkat titik-per-titik**, bukan urutan internal front.

### 4.3 Kelayakan solusi

Seluruh 87 solusi Pareto final didekode ulang dan diperiksa:

- `served_orders > 0` untuk semua solusi;
- `min(soc_after) >= 0,10 - 10^{-6}` pada setiap event;
- `max(end_min) <= 1320 + 10^{-6}`.

Hasil: **0 pelanggaran SoC, 0 pelanggaran waktu, 0 solusi tanpa order**.

### 4.4 Non-dominasi timbal balik

Untuk setiap pasangan solusi Pareto $i\neq j$, diperiksa apakah $i$ mendominasi $j$. Hasil: **0 pasangan terdominasi** dari 87 solusi. Artinya `pareto_F` benar-benar merupakan *front* non-dominated.

### 4.5 Determinisme

Dua eksekusi dengan `seed=42` menghasilkan:

- `pareto_F` dan `pareto_X` identik;
- seluruh `R_F` dan `survived_mask` pada setiap snapshot identik.

Determinisme berasal dari tiga sumber: RNG pymoo yang di-seed, *decoder* tanpa RNG, dan pemilihan SPKLU yang deterministik.

### 4.6 Tabel `VALIDASI` otomatis di notebook

Notebook menjalankan tabel validasi berikut dan berhenti (`assert`) bila ada yang gagal:

| Pemeriksaan | Jumlah kasus | Harapan | Hasil |
|---|---:|---|---|
| Decoding kromosom mainan | 1 | $Z_1=0{,}192$ kWh; $Z_2=16.000$ IDR; idle 946,5 menit | Lolos |
| NDS vs pymoo | 4 | partisi identik | 0 kasus berbeda |
| Crowding vs pymoo | 13 front | selisih $<10^{-9}$ | 0 front berbeda; selisih $1{,}11\times10^{-16}$ |
| Kelayakan Pareto | 87 | SoC ≥ 10%; selesai ≤ 22.00 | 0 pelanggaran |
| Non-dominasi | 87 | 0 pasangan terdominasi | 0 pasangan |
| Determinisme | 2 | identik bit-per-bit | identik |

Status akhir: **semua validasi lolos**.

### 4.7 Verifikasi eksekusi *headless*

Perintah:

```bash
source venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 \
  notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb
```

Hasil: **21 sel kode tereksekusi, 0 error, 0 stderr**, seluruh artefak terbentuk.

---

## 5. Analisis Solusi Pareto dan Implikasi Operasional

### 5.1 Konvergensi

| Generasi | Hypervolume | $\lvert F_1\rvert$ | Energi minimum (kWh) | Pendapatan maksimum (IDR) |
|---:|---:|---:|---:|---:|
| 1 | 28.231.416 | 22 | 0,393 | 311.477 |
| 15 | 31.451.520 | 94 | 0,075 | 351.605 |
| 50 | 32.404.080 | 100 | 0,075 | 363.686 |
| 100 | 34.181.400 | 100 | 0,075 | 387.317 |
| 150 | 34.190.922 | 100 | 0,075 | 387.406 |

Peningkatan HV dari generasi 1 ke 150 adalah **+21,11%**. Kardinalitas $|F_1|$ tumbuh dari 22 menjadi 100, menunjukkan bahwa populasi akhir terisi solusi non-dominated yang beragam. HV mendatar di sekitar generasi 100–150, menandakan konvergensi.

### 5.2 Tiga arketipe strategi

| Strategi | Energi (kWh) | Pendapatan (IDR) | Order | SPKLU | Idle (menit) | `accept_cutoff` | `θ_low` | `θ_target` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hemat energi | 0,075 | 16.000 | 1 | 0 | 954 | 0,848 | 0,235 | 0,747 |
| Knee seimbang | 2,334 | 241.344 | 12 | 1 | 790 | 0,445 | 0,222 | 0,602 |
| Pendapatan maksimum | 5,143 | 387.406 | 20 | 3 | 589 | 0,260 | 0,235 | 0,751 |

*Trade-off* rata-rata dari strategi hemat energi ke pendapatan maksimum:

$$
\frac{387.406-16.000}{5{,}143-0{,}075}\approx 73.285\text{ IDR per kWh tambahan}.
$$

Angka ini bukan "harga" yang harus dibayar, melainkan **laju pertukaran** di *front* Pareto: setiap tambahan 1 kWh energi yang dikonsumsi berkorelasi dengan tambahan pendapatan bersih sekitar 73 ribu IDR pada segmen *front* ini.

### 5.3 Tafsiran tiga strategi

**Hemat energi (min-energy).** `accept_cutoff` sangat tinggi (0,848): hanya order dengan prioritas tertinggi yang diterima. Hasilnya satu order, tanpa pengisian daya, dan energi minimum. Strategi ini cocok ketika baterai hampir habis, akses SPKLU buruk, atau pengemudi ingin menekan biaya listrik. Namun pendapatan bersih hanya 16.000 IDR—jauh di bawah potensi harian.

**Knee seimbang.** `accept_cutoff` menengah (0,445): 12 order dilayani, satu kali pengisian daya, energi 2,33 kWh, pendapatan 241.344 IDR. Strategi ini merupakan kompromi paling seimbang dan paling masuk akal untuk operasi harian normal. `θ_target` rendah (0,602) berarti pengisian daya singkat—cukup untuk menyelesaikan sisa shift tanpa menghabiskan waktu di SPKLU.

**Pendapatan maksimum (max-income).** `accept_cutoff` rendah (0,260): 20 order dilayani, tiga kali pengisian daya, energi 5,14 kWh, pendapatan 387.406 IDR. Strategi ini cocok ketika pengemudi mengejar target bonus platform dan SPKLU mudah diakses. Namun waktu idle turun menjadi 589 menit karena lebih banyak waktu digunakan untuk mengemudi dan mengisi daya.

### 5.4 Sensitivitas kapasitas baterai

Eksperimen membandingkan 1,5 kWh, 2,0 kWh, dan 3,0 kWh dengan data, seed, dan parameter evolusi yang sama.

| Kapasitas | Pendapatan terbaik (IDR) | Energi minimum (kWh) | Median pendapatan (IDR) | $\lvert$Pareto$\rvert$ | HV akhir |
|---:|---:|---:|---:|---:|---:|
| 1,5 kWh | 366.414 | 0,075 | 204.840 | 86 | 24.272.958 |
| 2,0 kWh | 387.406 | 0,075 | 220.410 | 87 | 34.190.922 |
| 3,0 kWh | 393.205 | 0,082 | 238.800 | 89 | 52.372.449 |

Pendapatan terbaik naik dari 366 ribu menjadi 393 ribu IDR (+7,3%) ketika kapasitas dinaikkan dari 1,5 ke 3,0 kWh. Hypervolume naik jauh lebih tajam (lebih dari dua kali lipat), menunjukkan bahwa baterai yang lebih besar tidak hanya menaikkan pendapatan maksimum tetapi juga **memperluas ruang strategi** yang tersedia.

**Uji Wilcoxon signed-rank.** *Front* Pareto dari dua kapasitas dibandingkan pada **grid energi yang sama** (40 titik yang tumpang-tindih). Pendapatan bersih diinterpolasi pada grid tersebut, lalu diuji satu sisi dengan $H_1$: kapasitas lebih besar memberi pendapatan lebih tinggi pada energi yang sama.

| Perbandingan | n titik | Statistik | p-value | Keputusan |
|---|---:|---:|---:|---|
| 3,0 kWh > 1,5 kWh | 40 | 761,0 | $8{,}17\times10^{-8}$ | signifikan |
| 2,0 kWh > 1,5 kWh | 40 | 656,0 | $1{,}03\times10^{-4}$ | signifikan |
| 3,0 kWh > 2,0 kWh | 40 | 728,0 | $2{,}08\times10^{-6}$ | signifikan |

Pada $\alpha=0,05$, ketiga perbandingan signifikan. Secara operasional, ini mendukung investasi baterai yang lebih besar **jika** pengemudi dapat memanfaatkan tambahan jangkauan untuk melayani lebih banyak order. Namun perlu dicatat bahwa titik-titik grid berasal dari *front* yang sama (bukan sampel independen), sehingga uji ini paling tepat dibaca sebagai **indikasi kuat**, bukan bukti statistik dengan asumsi independensi penuh. Untuk klaim yang lebih kuat, eksperimen multi-seed dengan uji berpasangan antar-seed direkomendasikan.

### 5.5 Rekomendasi operasional

1. **Gunakan strategi knee sebagai default harian.** Ia memberikan pendapatan yang layak (241 ribu IDR) dengan energi dan waktu pengisian yang moderat.
2. **Pilih hemat energi saat baterai kritis atau akses SPKLU buruk.** Jangan memaksakan order tambahan jika risiko kehabisan daya tinggi.
3. **Pilih pendapatan maksimum saat ada bonus platform dan SPKLU mudah dijangkau.** Pastikan waktu pengisian tidak melewati jendela order yang menguntungkan.
4. **Investasi baterai lebih besar masuk akal jika order padat.** Sensitivitas menunjukkan pendapatan dan HV meningkat, tetapi manfaatnya bergantung pada ketersediaan demand dan waktu.
5. **Pantau `accept_cutoff` dan `θ_target`.** Kedua gen ini paling menjelaskan perbedaan strategi; `θ_low` relatif stabil di sekitar 0,22–0,24.

### 5.6 Keterbatasan

- Model bersifat *offline deterministic*; permintaan dan lalu lintas nyata bersifat stokastik.
- Hanya satu pengemudi; interaksi antar-pengemudi dan ketersediaan SPKLU bersama tidak dimodelkan.
- Biaya listrik dan tarif platform dianggap konstan.
- Uji sensitivitas menggunakan satu seed utama; variasi antar-seed belum dieksplorasi secara penuh.
- *Decoder* memilih SPKLU secara greedy; solusi yang lebih baik mungkin memerlukan perencanaan pengisian daya yang lebih global.
- *Crowding distance* pymoo membagi dengan $M$; interpretasi absolutnya berbeda dari definisi "jumlah" pada beberapa literatur, meskipun peringkatnya ekuivalen.

---

## 6. Panduan Menjalankan Aplikasi dan Reproduksi Eksperimen

### 6.1 Persiapan lingkungan

```bash
cd nsga2-surakarta-evrp
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# untuk notebook:
pip install jupyter nbconvert nbformat ipykernel pytest
```

Seluruh dependensi inti sudah tercantum di `requirements.txt`. Aplikasi berjalan **offline**; bila `data/spklu_stations.csv` tidak tersedia, `data/loader.py` memakai empat SPKLU fallback.

### 6.2 Menjalankan Streamlit

```bash
source venv/bin/activate
streamlit run app.py
```

Buka `http://localhost:8501`. Struktur tab:

| Tab | Isi |
|---|---|
| **1. NSGA-II Step-by-Step Explainer** | 5 sub-langkah: anatomi kromosom + kromosom manual interaktif; $P_0$ vs $F_1$; mikroskop reproduksi dengan pemilih generasi; seleksi lingkungan dengan slider generasi dan toggle *survivor/eliminated*; *Pareto trade-off* + *knee point* |
| **2. NSGA-II Evolution Process** | animasi evolusi, slider generasi, kurva HV, kardinalitas front |
| **3. Population & Chromosome Inspector** | *gene heatmap*, *policy trade-off*, inspektur kromosom tunggal |
| **4. Surakarta Route Map** | peta Folium rute, *deadhead*, detour SPKLU, tombol min-energy/knee/max-income |
| **5. Driver Shift Telemetry & Log** | kurva SoC, pendapatan vs biaya, tabel event, unduh CSV |

Tab 1 dapat digunakan **tanpa menjalankan optimasi** karena dilengkapi skenario pratinjau. Untuk data nyata, tekan **Run NSGA-II Optimization** atau **Run quick demo (30 × 20)** di sidebar.

### 6.3 Menjalankan notebook

```bash
source venv/bin/activate
jupyter notebook notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb
```

atau eksekusi *headless*:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 \
  notebooks/NSGA2_EVRPTW_Surakarta_Analysis.ipynb
```

Notebook akan:

1. Menemukan akar repositori secara otomatis dan berpindah ke sana.
2. Menjalankan NSGA-II penuh (100 × 150) dengan `seed=42`.
3. Menjalankan validasi otomatis dan berhenti bila ada yang gagal.
4. Menghasilkan 11 gambar, 10 tabel wajib, 6 data mentah, dan `hasil_nsga2_evrptw.zip`.

### 6.4 Menjalankan pengujian

```bash
source venv/bin/activate
pytest -q
```

Untuk memeriksa paritas secara manual:

```python
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from core.nsga2_tracer import fast_non_dominated_sort, calculate_crowding_distance

F = np.random.default_rng(0).random((60, 2))
assert [set(f) for f in fast_non_dominated_sort(F)] == [
    set(int(i) for i in f) for f in NonDominatedSorting().do(F)
]
for front in fast_non_dominated_sort(F):
    np.testing.assert_allclose(
        calculate_crowding_distance(F[front]),
        calc_crowding_distance(F[front]),
        rtol=0, atol=1e-12,
    )
```

### 6.5 Artefak keluaran

| Berkas | Isi |
|---|---|
| `hasil/gambar01_peta_skenario_surakarta.png` | peta depot, order, SPKLU |
| `hasil/gambar02_anatomi_kromosom.png` | diagram $N+3$ gen |
| `hasil/gambar03_decoding_satu_kromosom.png` | Gantt + lintasan SoC satu kromosom |
| `hasil/gambar04_populasi_awal_p0.png` | heatmap gen + sebaran $P_0$ |
| `hasil/gambar05_reproduksi_sbx_pm.png` | mikroskop SBX/PM |
| `hasil/gambar06_nsga2_sorting_crowding.png` | konsep dominasi, pool $R_t$, pemotongan *crowding* |
| `hasil/gambar07_evolusi_pareto_generasi.png` | populasi pada generasi 1, 15, 50, 150 |
| `hasil/gambar08_kurva_konvergensi_hv.png` | HV dan $\lvert F_1\rvert$ |
| `hasil/gambar09_analisis_pareto_kebijakan.png` | *front* final + *parallel coordinates* |
| `hasil/gambar10_profil_shift_tiga_strategi.png` | SoC dan pendapatan tiga strategi |
| `hasil/gambar11_sensitivitas_baterai.png` | sensitivitas kapasitas baterai (lampiran) |
| `hasil/T01_data_skenario.csv` | data order |
| `hasil/T02_parameter_eksperimen.csv` | tabel parameter |
| `hasil/T03_validasi.csv` | tabel validasi |
| `hasil/T04_populasi_awal_p0.csv` | objektif $P_0$ |
| `hasil/T05_trace_reproduksi.csv` | gen induk/anak |
| `hasil/T06_seleksi_lingkungan.csv` | $R_t$, front, crowding, survival |
| `hasil/T07_konvergensi.csv` | HV dan $\lvert F_1\rvert$ per generasi |
| `hasil/T08_pareto_representatif.csv` | tiga arketipe |
| `hasil/T09_sensitivitas_baterai.csv` | ringkasan sensitivitas |
| `hasil/T10_uji_wilcoxon.csv` | hasil uji statistik |
| `hasil_nsga2_evrptw.zip` | arsip seluruh artefak |

### 6.6 Pemecahan masalah

| Gejala | Penyebab | Solusi |
|---|---|---|
| `ModuleNotFoundError: config` | Notebook dijalankan dari folder lain | Notebook otomatis mencari akar repo; pastikan `config.py` ada di salah satu *parent directory* |
| `pymoo` error saat NDS | Versi pymoo sangat lama | Gunakan `pymoo>=0.6.1` |
| Streamlit tidak menampilkan peta | `streamlit-folium` belum terpasang | `pip install streamlit-folium` |
| Semua tab kosong | Belum ada run | Tekan **Run quick demo** di sidebar |
| Hasil berbeda dari laporan | Seed/parameter diubah | Gunakan `seed=42`, populasi 100, generasi 150, 28 order |

---

## 7. Lampiran

### 7.1 Peta berkas

```text
nsga2-surakarta-evrp/
├── app.py                          # Streamlit 5 tab
├── config.py                       # SimConfig
├── requirements.txt
├── data/
│   ├── loader.py                   # SPKLU, order, matriks
│   └── spklu_stations.csv
├── core/
│   ├── simulator.py                # decoder deterministik
│   ├── problem.py                  # EVRPTWProblem (pymoo)
│   ├── nsga2_tracer.py             # NDS, crowding, trace, knee
│   └── optimizer.py                # run_nsga2 + TracingNSGA2
├── viz/
│   ├── algorithm_explainer.py      # matplotlib + plotly
│   ├── evolution_plots.py
│   ├── chromosome_plots.py
│   ├── telemetry_plots.py
│   └── map_view.py
├── notebooks/
│   └── NSGA2_EVRPTW_Surakarta_Analysis.ipynb
├── tests/
│   └── test_nsga2_core.py
├── docs/
│   └── IMPLEMENTASI_NSGA2_EVRPTW.md
└── hasil/                          # artefak generated
```

### 7.2 Glosarium

| Istilah | Arti |
|---|---|
| **EVRPTW** | *Electric Vehicle Routing Problem with Time Windows* |
| **Random key** | Gen kontinu yang berfungsi sebagai skor prioritas, bukan posisi rute langsung |
| **Decoding** | Proses mengubah kromosom menjadi jadwal shift nyata |
| **Pareto dominance** | $a\prec b$ bila $a$ tidak lebih buruk di semua objektif dan lebih baik di minimal satu |
| **Pareto front** | Himpunan solusi yang saling non-dominated |
| **Crowding distance** | Ukuran kepadatan lokal solusi pada suatu front |
| **Knee point** | Solusi dengan kompromi terbaik terhadap titik utopia |
| **Hypervolume** | Volume ruang objektif yang didominasi front terhadap titik referensi |
| **SBX** | *Simulated Binary Crossover* |
| **PM** | *Polynomial Mutation* |
| **Elitism** | Menjaga solusi terbaik dari generasi sebelumnya |
| **Glass-box** | Sistem yang merekam dan memaparkan mekanika internalnya secara transparan |

### 7.3 Referensi

1. Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). *A fast and elitist multiobjective genetic algorithm: NSGA-II*. IEEE Transactions on Evolutionary Computation, 6(2), 182–197.
2. pymoo — *Multi-objective Optimization in Python*. https://pymoo.org
3. Blank, J., & Deb, K. (2020). *pymoo: Multi-objective Optimization in Python*. IEEE Access, 8, 89497–89509.
4. Toth, P., & Vigo, D. (2014). *Vehicle Routing: Problems, Methods, and Applications*. SIAM.
5. Kementerian Energi dan Sumber Daya Mineral RI. *SPKLU Surakarta* (data stasiun pengisian kendaraan listrik).
6. Wilcoxon, F. (1945). *Individual comparisons by ranking methods*. Biometrics Bulletin, 1(6), 80–83.

---

**Status verifikasi akhir**

- `pytest -q` → **9 passed**.
- Notebook *headless* → **0 error, 0 stderr**; 21 sel kode tereksekusi.
- Seluruh gambar `gambar01`–`gambar10` dan tabel `T01`–`T10` tersedia di `hasil/`.
- Arsip `hasil_nsga2_evrptw.zip` tersedia.
- Streamlit *smoke test* (`streamlit.testing.v1.AppTest`) → **5 tab dan 5 sub-langkah tanpa exception**, baik dengan maupun tanpa run.
