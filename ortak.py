"""CineMetrics ortak modül.

Bölme tohumu, CV katları, ön işleme, metrikler ve model kurulumları burada.
İki notebook da buradan çağırıyor ki aynı şartlarda çalışsın.
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# sabitler ve klasörler
RANDOM_STATE = 42
HEDEF = "is_successful"
VERI_DIR = "data"
SONUC_DIR = "sonuclar"
GRAFIK_DIR = "grafikler"
for _d in (VERI_DIR, SONUC_DIR, GRAFIK_DIR):
    os.makedirs(_d, exist_ok=True)

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# birincil metrik f1_macro
OLCUTLER = {
    "f1_macro": "f1_macro",
    "bal_acc": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
OLCUT_ADI = {"f1_macro": "F1-Makro", "bal_acc": "Dengeli Doğr.",
             "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}

SAYISAL = ["runtime", "release_year", "release_month", "title_len",
           "original_title_len", "overview_word_count", "tagline_len", "keyword_count"]
BAYRAK = ["adult", "has_tagline", "has_homepage"]
ETIKET = {"genres": 20, "production_companies": 20,
          "production_countries": 15, "spoken_languages": 15}


# veri okuma
def egitim_verisi():
    df = pd.read_csv(f"{VERI_DIR}/train_data.csv")
    return df.drop(columns=[HEDEF]), df[HEDEF]


def test_verisi():
    """Sadece en sonda final modeli ölçerken çağrılacak."""
    df = pd.read_csv(f"{VERI_DIR}/test_data.csv")
    return df.drop(columns=[HEDEF]), df[HEDEF]


# ön işleme
class EtiketKodlayici(BaseEstimator, TransformerMixin):
    """Virgülle ayrılmış sütunları 0/1 yapar (en sık top_n)."""

    def __init__(self, top_n=20):
        self.top_n = top_n

    @staticmethod
    def _ayir(metin):
        return [t.strip() for t in str(metin).split(",") if t.strip()]

    @staticmethod
    def _seri(X):
        s = X.iloc[:, 0] if hasattr(X, "iloc") else pd.Series(X[:, 0])
        return s.astype(object).where(s.notna(), "")

    def fit(self, X, y=None):
        self.vec_ = CountVectorizer(tokenizer=self._ayir, token_pattern=None,
                                    lowercase=False, binary=True, max_features=self.top_n)
        self.vec_.fit(self._seri(X))
        return self

    def transform(self, X):
        return self.vec_.transform(self._seri(X)).toarray().astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        on_ek = input_features[0] if input_features is not None else "etiket"
        return np.array([f"{on_ek}__{t}" for t in self.vec_.get_feature_names_out()], dtype=object)


def on_isleyici_kur(haric=()):
    """Ortak ön işleme. haric ile bazı sütunları dışarıda bırakabiliyoruz."""
    var = lambda sutunlar: [s for s in sutunlar if s not in haric]
    adimlar = [
        ("butce", make_pipeline(
            FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler()), var(["budget"])),
        ("sayisal", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), var(SAYISAL)),
        ("bayrak", SimpleImputer(strategy="most_frequent"), var(BAYRAK)),
        ("dil", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
         var(["original_language"])),
    ]
    adimlar += [(s, EtiketKodlayici(n), [s]) for s, n in ETIKET.items() if s not in haric]
    return ColumnTransformer([a for a in adimlar if a[2]], remainder="drop",
                             verbose_feature_names_out=False)


# modeller
class DengeliKNN(ClassifierMixin, BaseEstimator):
    """k-NN için class_weight olmadığından fit içinde alt örnekleme yapıyoruz."""

    def __init__(self, n_neighbors=25, random_state=RANDOM_STATE):
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, sayi = np.unique(y, return_counts=True)
        rng = np.random.RandomState(self.random_state)
        sec = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == s), sayi.min(), replace=False)
                                      for s in self.classes_]))
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors).fit(X[sec], y[sec])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        return self.knn_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def modeller_kur():
    """3 temel, 2 topluluk modeli. CV paralel çalışıyor diye RF'de n_jobs=1."""
    ortak = dict(class_weight="balanced", random_state=RANDOM_STATE)
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, **ortak),
        "k-NN": DengeliKNN(n_neighbors=25),
        "Karar Ağacı": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, **ortak),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16,
                                                min_samples_leaf=10, n_jobs=1, **ortak),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, max_depth=8,
                                                               learning_rate=0.05, **ortak),
    }


def kukla_kur():
    return DummyClassifier(strategy="most_frequent")


def l1_lojistik(C=0.1):
    """sklearn 1.8 sonrası penalty yerine l1_ratio kullanılıyor."""
    surum = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    ceza = {"l1_ratio": 1.0} if surum >= (1, 8) else {"penalty": "l1"}
    return LogisticRegression(solver="liblinear", C=C, class_weight="balanced",
                              random_state=RANDOM_STATE, **ceza)


def boru_hatti(model, secici=None):
    adimlar = [("prep", on_isleyici_kur())]
    if secici is not None:
        adimlar.append(("secim", clone(secici)))
    return Pipeline(adimlar + [("model", model)])


def oylama_kur(secim_pipe, rf_pipe, hgb_pipe):
    """Ayarlı RF ve HGB olasılık ortalaması (soft voting)."""
    p = clone(secim_pipe)
    p.set_params(model=VotingClassifier(
        [("rf", clone(rf_pipe.named_steps["model"])), ("hgb", clone(hgb_pipe.named_steps["model"]))],
        voting="soft"))
    return p


def secilen_oznitelikler(pipe, X, y):
    """Seçim adımından sonra kalan sütun adlarını döndürür."""
    on = clone(pipe.named_steps["prep"]).fit(X, y)
    adlar = on.get_feature_names_out()
    if "secim" not in pipe.named_steps:
        return list(adlar)
    sec = clone(pipe.named_steps["secim"]).fit(on.transform(X), y)
    return list(adlar[sec.get_support()])


# değerlendirme
def _satir(model, yol, n_oz, kat, egitim_f1, sure):
    s = {"Model": model, "Öznitelik yolu": yol, "Öznitelik sayısı": n_oz}
    for k in OLCUTLER:
        s[f"{k}_ort"], s[f"{k}_ss"] = float(np.mean(kat[k])), float(np.std(kat[k]))
    s["egitim_f1"] = egitim_f1
    s["sure"] = sure
    s["f1_katlar"] = [float(v) for v in kat["f1_macro"]]
    return s


def cd_degerlendir(ad, pipe, X, y, yol, n_oz):
    r = cross_validate(pipe, X, y, cv=SKF, scoring=OLCUTLER, n_jobs=-1, return_train_score=True)
    s = _satir(ad, yol, n_oz, {k: r[f"test_{k}"] for k in OLCUTLER},
               float(r["train_f1_macro"].mean()), float(r["fit_time"].mean()))
    print(f"{ad:<24}{yol:<18}ÇD F1-Makro = {s['f1_macro_ort']:.4f} ± {s['f1_macro_ss']:.4f}")
    return s


def ayarla(ad, pipe, dagilim, X, y, yol, n_iter, varsayilan):
    """RandomizedSearchCV ile parametre arama. Varsayılanı geçemezse eskisini tutar."""
    ara = RandomizedSearchCV(pipe, dagilim, n_iter=n_iter, scoring=OLCUTLER, refit="f1_macro",
                             cv=SKF, n_jobs=-1, random_state=RANDOM_STATE, return_train_score=True)
    ara.fit(X, y)
    if varsayilan["f1_macro_ort"] >= ara.best_score_:
        print(f"{ad}: arama ({ara.best_score_:.4f}) varsayılanı ({varsayilan['f1_macro_ort']:.4f}) geçemedi; "
              "varsayılan ayarlar korundu.")
        return dict(varsayilan, Model=f"{ad} (ayarlı)"), clone(pipe).fit(X, y)
    i, c = ara.best_index_, ara.cv_results_
    kat = {k: [c[f"split{j}_test_{k}"][i] for j in range(SKF.get_n_splits())] for k in OLCUTLER}
    s = _satir(f"{ad} (ayarlı)", yol, len(secilen_oznitelikler(ara.best_estimator_, X, y)), kat,
               float(c["mean_train_f1_macro"][i]), float(c["mean_fit_time"][i]))
    print(f"{ad}: en iyi ÇD F1-Makro = {s['f1_macro_ort']:.4f} ± {s['f1_macro_ss']:.4f}")
    print("   ", ara.best_params_)
    return s, ara.best_estimator_


ESIKLER = np.round(np.arange(0.20, 0.801, 0.01), 2)


def _en_iyi_esik(y, p):
    return float(ESIKLER[int(np.argmax([f1_score(y, p >= t, average="macro") for t in ESIKLER]))])


def esik_ayarla(satir, pipe, X, y):
    """Her katın eşiğini diğer 4 katın tahminlerinden bulur."""
    p = cross_val_predict(pipe, X, y, cv=SKF, n_jobs=-1, method="predict_proba")[:, 1]
    y_ = np.asarray(y)
    f1, bal = [], []
    for _, d in SKF.split(X, y):
        diger = np.setdiff1d(np.arange(len(y_)), d)
        t = _en_iyi_esik(y_[diger], p[diger])
        f1.append(f1_score(y_[d], p[d] >= t, average="macro"))
        bal.append(balanced_accuracy_score(y_[d], p[d] >= t))
    esik = _en_iyi_esik(y_, p)
    yeni = dict(satir, Model=satir["Model"] + " + eşik", egitim_f1=np.nan,
                f1_macro_ort=float(np.mean(f1)), f1_macro_ss=float(np.std(f1)),
                bal_acc_ort=float(np.mean(bal)), bal_acc_ss=float(np.std(bal)),
                f1_katlar=[float(v) for v in f1])
    print(f"Eşik = {esik:.2f} | ÇD F1-Makro: {satir['f1_macro_ort']:.4f} (0,50) -> {yeni['f1_macro_ort']:.4f}")
    return yeni, esik


def test_et(pipe, esik, Xte, yte):
    p = pipe.predict_proba(Xte)[:, 1]
    tahmin = (p >= esik).astype(int)
    return tahmin, {
        "f1_macro": float(f1_score(yte, tahmin, average="macro")),
        "bal_acc": float(balanced_accuracy_score(yte, tahmin)),
        "roc_auc": float(roc_auc_score(yte, p)),
        "pr_auc": float(average_precision_score(yte, p)),
    }


# tablo, özet yorum ve kayıt
def karsilastirma_tablosu(satirlar, nihai=None, test=None):
    """Sonuç tablosunu hazırlar, en iyi CV skorlarını yeşille işaretler."""
    t = pd.DataFrame({
        "Model": [s["Model"] for s in satirlar],
        "Öznitelik yolu": [s["Öznitelik yolu"] for s in satirlar],
        "Öznitelik sayısı": [s["Öznitelik sayısı"] for s in satirlar],
    })
    for k, ad in OLCUT_ADI.items():
        t[f"ÇD {ad}"] = [f"{s[k + '_ort']:.4f} ± {s[k + '_ss']:.4f}" for s in satirlar]
    t["Eğitim F1"] = ["-" if np.isnan(s["egitim_f1"]) else f"{s['egitim_f1']:.4f}" for s in satirlar]
    t["Eğitim-ÇD farkı"] = ["-" if np.isnan(s["egitim_f1"]) else f"{s['egitim_f1'] - s['f1_macro_ort']:.4f}"
                            for s in satirlar]
    t["Eğitim süresi (sn)"] = [f"{s['sure']:.2f}" for s in satirlar]
    if test is not None:
        for k, ad in OLCUT_ADI.items():
            t[f"Test {ad}"] = [f"{test[k]:.4f}" if s["Model"] == nihai else "-" for s in satirlar]

    def vurgula(df):
        stil = pd.DataFrame("", index=df.index, columns=df.columns)
        for k, ad in OLCUT_ADI.items():
            d = np.array([round(s[f"{k}_ort"], 4) for s in satirlar])
            stil.loc[d == d.max(), f"ÇD {ad}"] = "font-weight:bold;background-color:#d5ecd4;color:#000"
        return stil

    return t, t.style.apply(vurgula, axis=None).hide(axis="index")


def otomatik_yorum(satirlar, nihai, test, esik):
    """Tablodaki değerlerden kısa bir özet yorum çıkarır."""
    b = {(s["Model"], s["Öznitelik yolu"]): s for s in satirlar}
    kukla = next(s for s in satirlar if s["Model"].startswith("Dummy"))
    son = next(s for s in satirlar if s["Model"] == nihai)
    temel = son if not np.isnan(son["egitim_f1"]) else next(
        s for s in satirlar if s["Model"] == nihai.replace(" + eşik", ""))
    yol = son["Öznitelik yolu"]
    fark = {m: b[(m, yol)]["f1_macro_ort"] - b[(m, "Tümü")]["f1_macro_ort"] for m in modeller_kur()}
    acik = temel["egitim_f1"] - temel["f1_macro_ort"]
    return (
        f"**Kukla modele göre kazanç.** ÇD ile seçilen nihai model **{nihai}** ({yol}, "
        f"{son['Öznitelik sayısı']} öznitelik); ÇD F1-Makro {son['f1_macro_ort']:.4f} ± {son['f1_macro_ss']:.4f}, "
        f"kukla modelde {kukla['f1_macro_ort']:.4f}. PR-AUC {kukla['pr_auc_ort']:.4f} değerinden "
        f"{son['pr_auc_ort']:.4f} değerine çıkmıştır.\n\n"
        f"**Aşırı öğrenme.** {temel['Model']} için eğitim ile ÇD F1-Makro farkı {acik:.4f} "
        f"({'belirgin bir aşırı öğrenme eğilimi' if acik > 0.05 else 'sınırlı bir aşırı öğrenme eğilimi'}).\n\n"
        f"**Öznitelik seçiminin etkisi.** Aynı hiperparametrelerle, seçim yapılmış küme eksi tüm öznitelikler "
        f"(ÇD F1-Makro): " + ", ".join(f"{m} {v:+.4f}" for m, v in fark.items()) + ".\n\n"
        f"**Test.** Nihai model, {esik:.2f} karar eşiğiyle test kümesinde yalnızca bir kez ölçülmüştür: "
        f"F1-Makro {test['f1_macro']:.4f}, dengeli doğruluk {test['bal_acc']:.4f}, "
        f"ROC-AUC {test['roc_auc']:.4f}, PR-AUC {test['pr_auc']:.4f} "
        f"(ÇD ile test F1 farkı {test['f1_macro'] - son['f1_macro_ort']:+.4f})."
    )


def sonuclari_kaydet(uye, ad_soyad, satirlar, nihai, test, esik, pipe):
    with open(f"{SONUC_DIR}/{uye}_sonuclar.json", "w", encoding="utf-8") as f:
        json.dump({"uye": ad_soyad, "nihai": nihai, "esik": esik, "test": test,
                   "satirlar": satirlar}, f, ensure_ascii=False, indent=2)
    joblib.dump(pipe, f"{SONUC_DIR}/{uye}_nihai_model.joblib", compress=3)
    print("Kaydedildi:", f"{SONUC_DIR}/{uye}_*")


def permutasyon_onemi(pipe, X, y, baslik, dosya):
    """4 katta eğitip 5. katta permütasyon önemi çizer."""
    e, d = next(SKF.split(X, y))
    m = clone(pipe).fit(X.iloc[e], y.iloc[e])
    r = permutation_importance(m, X.iloc[d], y.iloc[d], scoring="average_precision",
                               n_repeats=5, random_state=RANDOM_STATE)
    t = (pd.DataFrame({"Öznitelik": X.columns, "Önem": r.importances_mean, "ss": r.importances_std})
         .sort_values("Önem", ascending=False).reset_index(drop=True))
    c = t.iloc[::-1]
    plt.figure(figsize=(8, 5.5))
    plt.barh(c["Öznitelik"], c["Önem"], xerr=c["ss"], color="#4C72B0")
    plt.title(baslik)
    plt.xlabel("Sütun karıştırılınca PR-AUC düşüşü")
    plt.ylabel("Ham öznitelik")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_DIR}/{dosya}", dpi=150)
    plt.show()
    return t