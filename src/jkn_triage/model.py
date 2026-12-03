import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def normalize(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return text


def build_model(random_state: int = 42, C: float = 1.0) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                ),
            ),
        ]
    )
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced", random_state=random_state)
    return Pipeline([("features", features), ("clf", clf)])


_RULES = [
    (
        "akun_login",
        r"otp|kode verif|sms|captcha|capcha|captha|log ?out|keluar sendiri|login|masuk akun|"
        r"verifikasi wajah|wajah|sandi|password|daftar akun",
    ),
    ("layanan", r"antri|antre|rujukan|faskes|poli|dokter|jadwal|iuran|bayar|peserta|pindah"),
    (
        "error_teknis",
        r"error|eror|lemot|lelet|loading|crash|tidak bisa dibuka|gak bisa dibuka|instal|"
        r"download|android|update|offline|koneksi",
    ),
    ("bukan_keluhan", r"membantu|mantap|terima kasih|makasih|bagus|keren|mudah"),
]


def keyword_baseline(texts) -> np.ndarray:
    out = []
    for t in texts:
        t = normalize(t)
        out.append(next((lab for lab, pat in _RULES if re.search(pat, t)), "keluhan_umum"))
    return np.array(out)


def oov_rate(model: Pipeline, texts) -> float:
    vocab = model.named_steps["features"].transformer_list[0][1].vocabulary_
    tokens = [w for t in texts for w in re.findall(r"\w+", normalize(t))]
    if not tokens:
        return 0.0
    return float(np.mean([w not in vocab for w in tokens]))
