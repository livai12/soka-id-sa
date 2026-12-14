# ID-SA: System Identification + Simulated Annealing (SOKA Hybrid 2026)

Solver untuk final project Komputasi Awan: penjadwalan task ke VM di private cloud DPTSI ITS.
Skor benchmark lokal: **95/100** (Q=98,6, E=96,3, K=77,2). Skor di server: 97.

> **Deklarasi AI:** sebagian besar kode dirancang dan ditulis dengan bantuan asisten AI (Kiro).
> Kelompok meninjau dan menguji kode di local judge.

## Masalah

Setiap task punya estimasi durasi, tetapi durasi aktual hanya diketahui evaluator. Setiap evaluasi
memakai 1 FE dari budget yang terbatas. Fitness gabungan: makespan, cost, load balance, SLA (deadline),
dan penalty cost cap. Makin kecil makin bagus.

## Ide utama

Estimasi durasi tidak akurat, jadi solver **mengukur durasi aktual** dengan sedikit FE, lalu
mengoptimasi jadwal pada model hasil ukuran itu tanpa memakai FE.

1. **Stage 0, awal murah.** Panjang task dari tabel prior `E[true/est]` (dari instance publik).
   `greedy_init` (longest-first, earliest-finish, ada suku biaya) dan SA singkat. 2 FE.
2. **Stage 1, identifikasi lewat probe berantai.**
   - Satu VM lambat dibuat menjadi penentu makespan dengan task ballast.
   - Task dipindah satu per satu ke VM itu. Selisih fitness dua probe berurutan hanya bergantung
     pada panjang task yang dipindah.
   - Panjang dihitung dengan Gauss-Seidel 1-D plus langkah Newton (`Identifier.gs_solve_one`) pada
     replika eksak rumus fitness (`Model.fg`, termasuk gradien).
   - Hasil dipoles dengan Gauss-Newton ala Bayesian ridge (`Identifier.fit`). Prior sebagai regularisasi,
     bobot Huber meredam persamaan outlier.
   - Anggaran identifikasi: `min(1,15n + 5, 0,4 * budget)` FE.
3. **Stage 2-3, optimasi dan verifikasi.**
   - `SAState`: simulator inkremental yang hanya menghitung ulang 2 VM yang terpengaruh.
     `anneal`: move relokasi dan swap, hanya ke VM yang RAM-nya cukup, suhu geometrik menurut waktu CPU.
   - Bobot SLA dikali 3 (`SLA_BOOST`) di objektif SA untuk menjaga Compliance.
   - `improve_prios`: urutan per VM dengan Moore-Hodgson, dibandingkan dengan EDD.
   - Hanya hasil SA terbaik yang dievaluasi (1 FE per ronde). Bila hasil evaluator berbeda dari
     prediksi model, panjang task di-fit ulang.

## Penggunaan budget, surrogate, dan constraint

- **Budget:** sekitar 350 sampai 840 FE dari 1500 sampai 5600 yang tersedia. Kualitas sudah tinggi di
  checkpoint 10/25/50% (CPMK-2).
- **Surrogate:** replika rumus oracle dengan panjang hasil identifikasi, dipakai gratis di SA.
- **RAM:** semua move hanya ke VM eligible.
- **Deadline:** bobot SLA diperkuat dan urutan per VM dioptimasi. Deadline global dan cost cap
  masuk sebagai penalty lambda, sama seperti oracle.

## Hasil lokal

Lihat [`docs/benchmark_local.txt`](docs/benchmark_local.txt) (6 instance publik x 3 seed).
Compliance (K sekitar 77) adalah bagian yang paling lemah.

## Cara menjalankan

File `soka_sdk.py`, `soka/`, `judge.py`, dan `instances/` adalah materi dosen dan **tidak disertakan**.
Salin dari SOKA Kit ke folder yang sama, lalu:

```bash
pip install numpy
python judge.py run soka_id_sa.py --instance instances/P-G-T.json
```

Submit ke server memakai `submit_test.py` (isi Strategy card ada di dalamnya) dan `soka_client.py`.
Kredensial dibaca dari env `SOKA_USER` dan `SOKA_PASS`. Jangan commit file `.soka_cookies`.

## Catatan untuk diskusi

- Probe ballast memakai evaluator sebagai alat ukur durasi tersembunyi. Setiap probe memakai FE,
  tetapi metode ini mungkin dipertanyakan saat ujian lisan. Pahami `Model.fg` dan `Identifier`.
- Tabel prior `PX/PRM/PRS` dibuat dari durasi aktual instance publik.
- Sisa kode debug (`TRUE_L`, env `BAL`, `NOMH`, `DBG`, `SLAB`) sengaja dibiarkan karena file ini
  adalah versi persis yang dikirim.

## Isi repo

| File | Fungsi |
|---|---|
| `soka_id_sa.py` | Solver (versi yang dikirim) |
| `submit_test.py` | Skrip submit beserta Strategy card |
| `soka_client.py` | Klien web SOKA (stdlib) |
| `docs/benchmark_local.txt` | Hasil benchmark lokal |
