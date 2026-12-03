# JKN Review Triage

Klasifikasi review Mobile JKN di Google Play ke 5 kategori (`akun_login`, `error_teknis`, `layanan`, `keluhan_umum`, `bukan_keluhan`), dengan laporan mingguan dan evaluasi model bulanan.

## Alur

**Mingguan (Selasa 07:00 WIB).** Ambil review 9 hari terakhir, samarkan data pribadi, validasi, prediksi semua review yang belum punya prediksi, lalu simpan laporan minggu Senin sampai Minggu yang baru lewat: lonjakan, drift, peringkat urgensi, kata yang naik. Jadwalnya Selasa supaya review Minggu malam sudah masuk semua.

**Bulanan (tanggal 1, 08:00 WIB).**

1. LLM melabeli 300 review acak dari 30 hari terakhir yang belum pernah dilabeli, semua panjang kecuali teks kosong.
2. Skor model di 300 label itu disimpan ke `monitoring_monthly`.
3. Data mentah dan label di-push ke DVC.
4. Model dilatih ulang kalau macro-F1 lebih dari 5 poin di bawah skor champion di `test_llm`.
5. Model baru dipakai hanya kalau mengalahkan baseline dan champion di 20% data terbaru.

Alarm drift mingguan memajukan evaluasi bulanan. Sampel diambil acak dari sebulan, karena 300 review terbaru hanya mewakili beberapa hari. Pembandingnya `test_llm` karena porsi review pendeknya (45,5%) mirip review yang masuk, sedangkan data uji promosi cuma 27,6%.

## Struktur

| Path | Isi |
| --- | --- |
| `src/jkn_triage/` | `ingest`, `pii`, `validate`, `label_llm`, `model`, `train`, `monitor`, `config` |
| `flows/pipeline.py` | Flow Prefect mingguan dan bulanan |
| `api/main.py` | FastAPI: `/predict`, `/health`, `/metrics` |
| `scripts/` | Perintah manual: label, eksperimen, replay, load test, laporan |
| `sweeps/`, `metrics/` | Konfigurasi sweep W&B dan hasil eksperimen |
| `data/splits/` | ID dua set ujian tetap, tidak pernah ikut training |
| `monitoring/` | Prometheus, tabel Postgres, dashboard Grafana |
| `docker-compose.yml`, `docker-compose.vm.yml` | Tujuh service dan override untuk VM |

## Model dan rumus

TF-IDF (kata 1-2 gram dan karakter 3-5 gram) + Logistic Regression multinomial. LLM hanya membuat label, tidak dipakai saat prediksi. Baseline: aturan kata kunci di `keyword_baseline`.

| Bagian | Rumus | Asal nilai |
| --- | --- | --- |
| Bobot TF-IDF | (1 + log tf) x idf, idf = ln((1 + N) / (1 + df)) + 1, normalisasi L2 | Default scikit-learn |
| Bobot W, b | P(kategori) = softmax(W.x + b) | Dipelajari dari data (cross-entropy + L2) |
| C | pilihan 0.5, 1, 2, 5, 10 | GridSearchCV + TimeSeriesSplit 4 fold di data train, dicatat di MLflow |
| Bobot kelas | n_data / (n_kelas x n_data_kelas) | `class_weight="balanced"` |
| Urgensi | (review + jumlah "membantu") x (minggu ini + 1) / (minggu lalu + 1) | Orang terdampak x rasio kenaikan |
| Lonjakan | minggu ini >= 2 x median 8 minggu sebelumnya, minimal 30 review | Ambang ditetapkan tim |
| Drift | PSI = sum((a - e) x ln(a / e)) terhadap 4 minggu sebelumnya > 0.2, atau porsi kata asing naik > 10 poin | Aturan umum PSI; ambang kata asing ditetapkan tim |
| Retrain | macro-F1 bulanan < macro-F1 champion di `test_llm` - 0.05 | Ambang ditetapkan tim |
| Verifikasi | kecocokan LLM dan manusia >= 80% di 100 review | CI 95% sekitar 8 poin |

### Peluang retrain palsu

`python -m scripts.simulate_retrain` mengambil ulang sampel 300 sebanyak 20.000 kali dari prediksi champion VM di `test_llm` (macro-F1 0,845, batas 0,795), jadi modelnya tidak berubah.

| Cara hitung | Peluang retrain terpicu per evaluasi |
| --- | --- |
| Skor acuan dianggap pasti | 5,9% |
| Skor acuan ikut diacak, karena juga cuma dari 400 review | 10,0% |

95% skor sampel ada di 0,783 sampai 0,897. Simulasi hanya menghitung acaknya sampel dan menganggap review bulanan mirip `test_llm`. Ambang 0,05 tetap dipakai karena retrain murah (CPU, tanpa label LLM tambahan) dan dijaga quality gate.

### Topik baru

Topik baru masuk ke kategori terdekat. Tandanya: `spikes`, `psi_4w`, `oov_rate`, dan `low_conf_share` di `monitoring_weekly`, serta tabel `rising_terms`. `lift` = (porsi minggu ini + 0.01) / (porsi 4 minggu sebelumnya + 0.01), hanya untuk kata yang muncul di minimal 5 review.

Kategori baru ditambah manusia: kalau satu topik muncul di `rising_terms` 3 minggu berturut-turut dan lebih dari 10% keluhan, tim mengubah `config.yaml`, menaikkan `prompt_version`, melabeli ulang, dan melatih ulang.

## Pelabel LLM

Semua pelabel dipanggil lewat client OpenAI. Pengaturannya di `config.yaml`: `llm` untuk pipeline, `labelers` untuk perbandingan.

| Nama | Model | Hasil di 100 label manusia |
| --- | --- | --- |
| `luna_medium` | gpt-6-luna, reasoning medium | 94%, dipakai pipeline |
| `terra_low` | gpt-6.1-terra, reasoning low | 94%, biaya sekitar 6x |
| `luna_none` | gpt-6-luna, tanpa reasoning | 93%, paling murah |
| `qwen_lokal`, `sealion_lokal` | Ollama di laptop | belum dijalankan |
| `groq_gpt_oss` | openai/gpt-oss-120b lewat Groq | belum dijalankan |

100 review itu semuanya minimal 5 kata. Review dikirim dengan nomor 1 sampai 20 per batch, bukan ID Google, supaya hemat token dan ID tidak salah salin. Token dan biaya setiap panggilan dicatat di `metrics/labeling_usage.csv` (tidak masuk git).

## Eksperimen model

Empat model dibandingkan di dua set ujian tetap: `metrics/model_comparison.csv`. Hasil sweep: `metrics/sweep_runs.csv` dan `sweeps.json`. Baris `0_produksi_tfidf_logreg` adalah champion lama di laptop. Skornya di `test_human` bocor, karena 74 dari 100 review ada di data latihnya.

```bash
pip install -r requirements-experiment.txt
python -m scripts.sweep_mlp
python -m scripts.sweep_indobert
python -m scripts.compare_models
```

`scripts/prepare_experiment.py` adalah pembuat set ujian dan label batch 2, dan menolak dijalankan ulang. `metrics/champion_report.json` dan `champion_confusion.csv` berasal dari champion 24 November (780 review uji).

## Menjalankan

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
cp .env.example .env
docker compose up -d --build
```

API 8001 (`/docs`), MLflow 5000, Prefect 4200, Prometheus 9090, Grafana 3000. Password admin Grafana dari `GF_SECURITY_ADMIN_PASSWORD` hanya dipakai saat volume Grafana pertama kali dibuat.

```bash
python -m jkn_triage.ingest --days 180
python -m scripts.verify_labels export verifikasi_baru.csv   # menolak kalau file sudah ada
python -m scripts.compare_labelers verifikasi.csv terra_low luna_medium luna_none
python -m scripts.verify_labels score verifikasi.csv
python -m jkn_triage.label_llm --n 2000
python -m jkn_triage.train
python -m scripts.report_champion

python flows/pipeline.py weekly          # atau monthly, force-retrain, serve
python -m scripts.replay 2026-09-07 2026-10-05
```

Replay menghitung ulang monitoring dari data asli yang tersimpan, ke tabel `replay_weekly`, `replay_urgency`, dan `replay_terms`, terpisah dari data live.

### VM Azure

```bash
docker compose -f docker-compose.yml -f docker-compose.vm.yml up -d --build
ssh -N -L 15000:127.0.0.1:5000 -L 14200:127.0.0.1:4200 -L 19090:127.0.0.1:9090 jkn-vm
```

API di 8000 dan Grafana di 3000. MLflow, Prefect, dan Prometheus hanya di localhost VM, dibuka lewat tunnel di port 15000, 14200, dan 19090. `config.yaml` ikut masuk image, jadi mengubahnya berarti build ulang. Jangan pakai `down -v`, supaya volume database tidak terhapus.

Volume Postgres yang dibuat sebelum kolom `retrain_threshold` ada perlu dijalankan sekali:

```sql
ALTER TABLE monitoring_monthly ADD COLUMN IF NOT EXISTS retrain_threshold DOUBLE PRECISION;
```

### Versi data (DVC)

Data mentah dan label dilacak DVC di Azure Blob Storage (`azure://dvc/jkn-triage`). Kredensial dibaca dari `.env`. SAS token dibuat di level container dengan izin read, add, create, write, list, dan ditulis dalam kutip satu karena berisi `&`.

```bash
set -a && . ./.env && set +a
dvc push data/raw/reviews.parquet.dvc data/labels/labels.parquet.dvc data/labels/test_llm_labels.parquet.dvc
dvc pull
```

Flow bulanan menjalankan `dvc add` dan `dvc push` di setiap run, dan md5-nya tercatat di log Prefect. Kredensial kosong: dilewati dengan peringatan. Push gagal: retrain batal dan flow Failed, tapi label dan skor tetap tersimpan.

## Tes dan CI

```bash
ruff check . && pytest -q
python -m scripts.load_test --url http://localhost:8001
```

| File | Isi |
| --- | --- |
| `test_data` | penyamaran data pribadi, validasi skema |
| `test_labeling` | jawaban LLM, batch gagal, sampel bulanan, perbandingan pelabel |
| `test_model` | model vs baseline, PSI, urgensi, lonjakan, aturan retrain |
| `test_train` | set ujian dibuang dari training, quality gate, skor acuan |
| `test_flows` | jadwal WIB, urutan flow bulanan, push DVC |
| `test_api`, `test_load_test` | endpoint, latensi, batas load test |
| `test_compose`, `test_dashboards` | compose, deploy, panel dan kolom tabel |
| `test_exp_data`, `test_experiment_split`, `test_simulate_retrain` | data eksperimen, aturan sweep, simulasi |

GitHub Actions: lint dan tes, build image, tes integrasi container API, load test 500 request dengan 10 bersamaan (gagal kalau p95 di atas 300 ms atau ada error), push image ke GHCR, lalu deploy ke VM lewat ssh.
