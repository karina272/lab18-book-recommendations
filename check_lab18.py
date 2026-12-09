from pathlib import Path
import platform
import sys
import itertools
import math
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, Lasso, ElasticNet, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score


import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


SEED = 42
CSV_PATH = Path(__file__).resolve().parent / "books_weight_safe.csv"

PRINT_BINDINGS = {"paperback", "hardcover", "mass market paperback"}
SHORT_LIMIT = 108


def print_passport():
    print("\nЗАДАНИЕ 1. ПАСПОРТ ПРОЕКТА")
    print("Тема: подбор печатной книги по жанру и доступному времени.")
    print("Пользователь: читатель, который хочет выбрать книгу на заданное время.")
    print("Проблема: для части изданий в каталоге неизвестно число страниц.")
    print("ML-задача: регрессия — прогноз числа страниц.")
    print("Вход модели: жанр, переплёт, исходный вес и название.")
    print("Вход читателя: желаемый жанр, время и скорость чтения.")
    print("Выход: книги с оценкой времени и указанием источника объёма.")
    print("Основная метрика: MAE в страницах. Дополнительная метрика: RMSE.")
    print("Ограничение: 250 слов на страницу — допущение, а не измерение.")
    print("Риск: исходный вес может относиться к другому изданию книги.")
    print(
        f"\nPython {platform.python_version()} | pandas {pd.__version__} | "
        f"scikit-learn {sklearn.__version__} | seed={SEED}"
    )

# ---------------------------------------------------------------------------------
# ЗАДАНИЕ 2. Подготовка данных
# ---------------------------------------------------------------------------------

def positive_numbers(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values.gt(0) & np.isfinite(values))

def load_catalog():
    print("\nЗАДАНИЕ 2. ДАННЫЕ")
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Файл {CSV_PATH.name} не найден. Помести в ту же папку.")

    raw = pd.read_csv(
        CSV_PATH, sep=None, engine="python",
        encoding="utf-8-sig", dtype=str, keep_default_na=False
    )

    required_columns = {"title", "genre_main", "binding_raw", "num_pages", "weight_available_g"}
    missing_columns = required_columns - set(raw.columns)
    if missing_columns:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(sorted(missing_columns))}")

    print(f"Исходный каталог: {len(raw)} строк, {len(raw.columns)} столбцов.")
    print(f"Полных дубликатов: {raw.duplicated().sum()}.")

    catalog = raw.drop_duplicates().copy()
    catalog["title"] = catalog["title"].str.strip()
    catalog["group"] = (
        catalog["title"].str.normalize("NFKC").str.casefold()
        .str.replace(r"[\W_]+", " ", regex=True).str.strip()
    )
    catalog["binding"] = catalog["binding_raw"].str.strip().str.casefold()
    catalog["genre"] = (
        catalog["genre_main"].str.strip().str.casefold()
        .replace({"": "unknown", "none": "unknown", "nan": "unknown"})
    )
    catalog["pages"] = positive_numbers(catalog["num_pages"])
    catalog["grams"] = positive_numbers(catalog["weight_available_g"])

    printed = catalog.loc[catalog["binding"].isin(PRINT_BINDINGS) & catalog["group"].ne("")].copy()
    labeled = printed.loc[printed["pages"].notna() & printed["grams"].notna()].copy()

    print(f"Печатных записей с названием: {len(printed)}.")
    print(f"Из них без числа страниц: {printed['pages'].isna().sum()}.")
    print(f"Из них без исходного веса: {printed['grams'].isna().sum()}.")
    print(f"Есть и страницы, и исходный вес: {len(labeled)}.")
    print("Число страниц неизвестно, но исходный вес есть:",
          int((printed["pages"].isna() & printed["grams"].notna()).sum()))

    ready_for_ml = printed["pages"].isna() & printed["grams"].notna()
    print(f"Страницы неизвестны, но исходный вес есть: {ready_for_ml.sum()}.")

    return printed, catalog

# ---------------------------------------------------------------------------------
# ЗАДАНИЕ 3. Разбиение
# ---------------------------------------------------------------------------------
def split_books(books):
    print("\nЗАДАНИЕ 3. РАЗБИЕНИЕ")

    split_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    dev_idx, test_idx = next(split_test.split(books, groups=books["group"]))
    dev = books.iloc[dev_idx].copy()
    test = books.iloc[test_idx].copy()

    split_val = GroupShuffleSplit(n_splits=1, test_size=15/85, random_state=43)
    train_idx, val_idx = next(split_val.split(dev, groups=dev["group"]))
    train = dev.iloc[train_idx].copy()
    val = dev.iloc[val_idx].copy()

    train_titles = set(train["group"])
    val_titles = set(val["group"])
    test_titles = set(test["group"])
    assert train_titles.isdisjoint(val_titles)
    assert train_titles.isdisjoint(test_titles)
    assert val_titles.isdisjoint(test_titles)

    print(f"Train:      {len(train)}")
    print(f"Validation: {len(val)}")
    print(f"Test:       {len(test)}")
    print("Одинаковые нормализованные названия не пересекаются между выборками.")

    return train, val, test

# ---------------------------------------------------------------------------------
# ЗАДАНИЕ 4–5. БАЗОВАЯ МОДЕЛЬ И ТРИ ЭКСПЕРИМЕНТА
# ---------------------------------------------------------------------------------
def show_eda(train):
    print("\nEDA ОБУЧАЮЩЕЙ ВЫБОРКИ")

    short_share = train["pages"].le(SHORT_LIMIT).mean()
    unknown_genre_share = train["genre"].eq("unknown").mean()
    weight_corr = train["grams"].corr(train["pages"], method="spearman")

    print(f"1. Медианное число страниц — {train['pages'].median():.0f}.")
    print(f"2. Среднее число страниц — {train['pages'].mean():.1f}.")
    print(f"3. Медианный исходный вес — {train['grams'].median():.1f} г.")
    print(f"4. Книги объёмом до {SHORT_LIMIT} страниц составляют {short_share:.1%}.")
    print(f"5. У {unknown_genre_share:.1%} записей нет каталожного жанра.")
    print(f"6. Корреляция Спирмена между весом и числом страниц — {weight_corr:.3f}.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(train["pages"], bins=40, color="steelblue")
    axes[0].axvline(SHORT_LIMIT, color="darkred", linestyle="--", label=f"{SHORT_LIMIT} страниц")
    axes[0].set(xlabel="Страницы", ylabel="Издания", title="Объём книг")
    axes[0].legend()

    axes[1].scatter(train["grams"], train["pages"], s=9, alpha=0.25)
    axes[1].set(xlabel="Исходный вес, г", ylabel="Страницы",
                title="Вес и объём издания")

    train["binding"].value_counts().plot.barh(ax=axes[2], color="seagreen")
    axes[2].set(xlabel="Издания", ylabel="", title="Виды переплёта")

    save_figure(fig, "00_первичный_анализ.png")

def make_model(kind, use_weight, use_title, seed=SEED):
    transforms = [
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["genre", "binding"])
    ]
    if use_weight:
        transforms.append(("weight", StandardScaler(), ["grams"]))
    if use_title:
        transforms.append((
            "title_words",
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=800,
                            strip_accents="unicode"),
            "title"
        ))

    if kind == "ridge":
        estimator = Ridge(alpha=1, solver="lsqr")
    else:
        estimator = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1
        )

    return make_pipeline(ColumnTransformer(transforms), estimator)

def run_experiments(train, val):
    print("\nЗАДАНИЯ 4–5. ГИПОТЕЗЫ ДО ЗАПУСКА")
    print("H1: исходный вес уменьшит MAE линейной модели.")
    print("H2: при тех же признаках случайный лес даст меньшую MAE против Ridge.")
    print("H3: добавление слов из названия уменьшит MAE случайного леса.")

    configs = [
        ("A", "Ridge: жанр и переплёт",       "ridge", False, False),
        ("B", "Ridge: добавлен вес",          "ridge", True,  False),
        ("C", "Лес: те же признаки, что в B", "forest", True,  False),
        ("D", "Лес: добавлено название",       "forest", True,  True),
        # Доп. эксперимент можно добавить позже
    ]

    features = ["genre", "binding", "grams", "title"]
    X_train = train[features]
    y_train = train["pages"]
    X_val = val[features]
    y_val = val["pages"]

    models = {}
    validation_predictions = {}
    rows = []

    for model_id, description, algorithm, use_weight, use_title in configs:
        print(f"\nОбучение {model_id}: {description}...")

        model = make_model(algorithm, use_weight, use_title)
        model.fit(X_train, y_train)

        pred = np.maximum(1, model.predict(X_val))

        models[model_id] = model
        validation_predictions[model_id] = pred

        rows.append({
            "ID": model_id,
            "Конфигурация": description,
            "MAE": mean_absolute_error(y_val, pred),
            "RMSE": np.sqrt(mean_squared_error(y_val, pred))
        })

    results = pd.DataFrame(rows).set_index("ID")
    print("\nРЕЗУЛЬТАТЫ НА VALIDATION, В СТРАНИЦАХ")
    print(results.round(2).to_string())

    print("\nВЫВОДЫ ПО ЭКСПЕРИМЕНТАМ")

    comparisons = [
        ("H1: добавление веса", "A", "B"),
        ("H2: замена Ridge на случайный лес", "B", "C"),
        ("H3: добавление названия", "C", "D"),
    ]

    for hypothesis, before, after in comparisons:
        old_mae = results.at[before, "MAE"]
        new_mae = results.at[after, "MAE"]
        difference = old_mae - new_mae

        if difference > 0:
            conclusion = f"ошибка уменьшилась на {difference:.2f} стр."
        elif difference < 0:
            conclusion = f"ошибка увеличилась на {-difference:.2f} стр."
        else:
            conclusion = "ошибка не изменилась."

        print(f"{hypothesis}: {old_mae:.2f} → {new_mae:.2f}; {conclusion}")

    best_id = results["MAE"].idxmin()
    best_model = models[best_id]

    print(f"\nЛучшая конфигурация по MAE: {best_id} — "
          f"{results.at[best_id, 'Конфигурация']}.")
    print(f"MAE на validation: {results.at[best_id, 'MAE']:.2f} страницы.")
    print("Финальный test пока не оценивался.")
    return best_model, best_id


# --------------------------------------------------------------------------------
# ============================================================
# ЛР №18. Продолжение того же файла check_lab18.py
# Выше остаются функции для заданий 1–5.
# Ниже: законченный сценарий, исследования, тесты и интерфейс.
# ============================================================

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib

from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.metrics import median_absolute_error
from sklearn.metrics import r2_score


# ------------------------------------------------------------
# Общие настройки прикладной части
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "lab18_result"
FIGURE_DIR = RESULT_DIR / "Графики"

RESULT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

MODEL_PATH = RESULT_DIR / "book_pages_model.joblib"
REPORT_PATH = RESULT_DIR / "results.json"
SUMMARY_PATH = RESULT_DIR / "Выводы.txt"

FEATURES = [
    "genre",
    "binding",
    "grams",
    "title",
]

WORDS_PER_PAGE = 250.0
DEFAULT_HOURS = 3.0
DEFAULT_SPEED = 150.0
DEFAULT_TOP = 5

# Условная стоимость ошибок для исследования.
# FP: слишком длинную книгу рекомендовали.
# FN: подходящую книгу не показали.
# Это сценарные веса, а не реальные деньги.
COST_FP = 3
COST_FN = 1

# Фиксируем сетку до просмотра финального теста.
# Положительный запас делает отбор осторожнее.
MARGIN_GRID = [
    0,
    5,
    10,
    15,
    20,
    25,
    30,
]

# Дополнительные эксперименты проводятся до финальной оценки.
# Финальный тест не выбирает ни модель, ни запас страниц.
RUN_INTERACTIVE = True


def section(number, title):
    print()
    print("=" * 72)
    print(f"{number}. {title}")
    print("=" * 72)


def save_figure(fig, filename):
    path = FIGURE_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"График сохранён: {path.name}")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_float_vector(values, name):
    result = np.asarray(values, dtype=float)

    if result.ndim != 1:
        raise ValueError(f"{name}: ожидался одномерный массив.")

    if result.size == 0:
        raise ValueError(f"{name}: массив пуст.")

    if not np.isfinite(result).all():
        raise ValueError(f"{name}: найдены NaN или бесконечность.")

    return result


def positive_input(value, name):
    # В русскоязычной консоли допустимы и 1.5, и 1,5.
    text = str(value).strip().replace(",", ".")

    try:
        number = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: введи число.") from None

    if not np.isfinite(number):
        raise ValueError(f"{name}: число должно быть конечным.")

    if number <= 0:
        raise ValueError(f"{name}: значение должно быть больше нуля.")

    return number


def read_top(value):
    number = positive_input(value, "Количество рекомендаций")

    if not number.is_integer():
        raise ValueError("Количество рекомендаций должно быть целым.")

    if number > 50:
        raise ValueError("За один запрос можно вывести до 50 книг.")

    return int(number)


def page_budget(hours, speed):
    h = positive_input(hours, "Время")
    s = positive_input(speed, "Скорость")
    budget = h * 60.0 * s / WORDS_PER_PAGE

    if not np.isfinite(budget):
        raise ValueError("Слишком большое значение времени или скорости.")

    return budget


def minutes_for_pages(pages, speed):
    p = positive_input(pages, "Страницы")
    s = positive_input(speed, "Скорость")
    return p * WORDS_PER_PAGE / s


def duration_text(minutes):
    value = max(0, round(float(minutes)))
    hours, remainder = divmod(value, 60)
    return f"{hours} ч {remainder:02d} мин"


def predict_pages(model, frame):
    if frame.empty:
        return np.array([], dtype=float)

    values = model.predict(frame.loc[:, FEATURES])
    values = as_float_vector(values, "Прогноз")

    if len(values) != len(frame):
        raise RuntimeError("Число прогнозов не совпало с числом книг.")

    return np.maximum(values, 1.0)


# ============================================================
# Задание 2. Дополнительный аудит данных
# ============================================================

def audit_catalog(printed):
    section("2Б", "Аудит пригодности записей")

    has_pages = printed["pages"].notna()
    has_weight = printed["grams"].notna()
    has_genre = printed["genre"].ne("unknown")

    counts = {
        "Печатных записей": int(len(printed)),
        "Страницы и вес известны": int((has_pages & has_weight).sum()),
        "Страницы есть, веса нет": int((has_pages & ~has_weight).sum()),
        "Вес есть, страниц нет": int((~has_pages & has_weight).sum()),
        "Нет ни страниц, ни веса": int((~has_pages & ~has_weight).sum()),
        "Можно оценить и отобрать по жанру": int(
            (~has_pages & has_weight & has_genre).sum()
        ),
    }

    for label, value in counts.items():
        print(f"{label}: {value}")

    partition_total = (
        counts["Страницы и вес известны"]
        + counts["Страницы есть, веса нет"]
        + counts["Вес есть, страниц нет"]
        + counts["Нет ни страниц, ни веса"]
    )

    if partition_total != len(printed):
        raise AssertionError("Категории полноты данных не образуют разбиение.")

    print(
        "Если число страниц известно, отсутствие веса "
        "не исключает книгу из пользовательской выдачи."
    )
    print(
        "Если неизвестны и страницы, и вес, система "
        "не придумывает объём книги."
    )

    return counts


def audit_groups(train, val, test):
    section("3Б", "Контроль отсутствия пересечений")

    parts = {
        "train": train,
        "validation": val,
        "test": test,
    }

    summary = {}

    for name, frame in parts.items():
        if frame.empty:
            raise ValueError(f"Выборка {name} оказалась пустой.")

        if frame["pages"].isna().any():
            raise AssertionError(f"В {name} есть неизвестный правильный ответ.")

        if frame["grams"].isna().any():
            raise AssertionError(f"В {name} есть строка без исходного веса.")

        if not frame["pages"].gt(0).all():
            raise AssertionError(f"В {name} есть неположительный объём.")

        summary[name] = {
            "rows": int(len(frame)),
            "titles": int(frame["group"].nunique()),
        }

        print(
            f"{name:12s}: {len(frame):6d} записей, "
            f"{frame['group'].nunique():6d} групп названий."
        )

    for left, right in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = set(parts[left]["group"]) & set(parts[right]["group"])

        if overlap:
            raise AssertionError(
                f"{left} и {right}: пересечение {len(overlap)} групп."
            )

        print(f"{left} / {right}: общих групп нет.")

    return summary


def plot_training_profile(train):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    train["pages"].plot.hist(
        ax=axes[0, 0],
        bins=45,
        color="steelblue",
    )
    axes[0, 0].axvline(SHORT_LIMIT, color="darkred", linestyle="--")
    axes[0, 0].set_title("Распределение страниц: train")
    axes[0, 0].set_xlabel("Страницы")

    train["grams"].plot.hist(
        ax=axes[0, 1],
        bins=45,
        color="seagreen",
    )
    axes[0, 1].set_title("Распределение исходного веса: train")
    axes[0, 1].set_xlabel("Граммы")

    common = train["genre"].value_counts().head(10).sort_values()
    common.plot.barh(ax=axes[1, 0], color="slateblue")
    axes[1, 0].set_title("Частые каталожные жанры")
    axes[1, 0].set_xlabel("Число записей")

    grouped = (
        train.groupby("binding")["pages"]
        .median()
        .sort_values()
    )
    grouped.plot.barh(ax=axes[1, 1], color="darkorange")
    axes[1, 1].set_title("Медианный объём по переплёту")
    axes[1, 1].set_xlabel("Страницы")

    save_figure(fig, "01_обучающая_выборка.png")


# ============================================================
# Задание 6. Общие метрики регрессии и пользовательского решения
# ============================================================

def regression_metrics(actual, predicted):
    y = as_float_vector(actual, "Правильные ответы")
    p = as_float_vector(predicted, "Прогнозы")

    if len(y) != len(p):
        raise ValueError("Длины массивов ответов и прогнозов различаются.")

    error = p - y
    absolute = np.abs(error)

    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "median_ae": float(median_absolute_error(y, p)),
        "p90_ae": float(np.quantile(absolute, 0.90)),
        "bias": float(np.mean(error)),
        "within_25": float(np.mean(absolute <= 25)),
        "within_50": float(np.mean(absolute <= 50)),
        "r2": (
            float(r2_score(y, p))
            if len(y) >= 2 and np.ptp(y) > 0
            else None
        ),
    }


def safe_ratio(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator / denominator)


def show_ratio(value):
    if value is None:
        return "не определено"
    return f"{value:.1%}"


def decision_metrics(actual, predicted, limit, margin=0):
    y = as_float_vector(actual, "Истинный объём")
    p = as_float_vector(predicted, "Предсказанный объём")

    if len(y) != len(p):
        raise ValueError("Число ответов и прогнозов различается.")

    true_short = y <= limit
    predicted_short = p + margin <= limit

    matrix = confusion_matrix(
        true_short,
        predicted_short,
        labels=[False, True],
    )

    tn, fp, fn, tp = (int(v) for v in matrix.ravel())

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "actual_short": tp + fn,
        "recommended": tp + fp,
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "cost": COST_FP * fp + COST_FN * fn,
        "margin": float(margin),
        "limit": float(limit),
    }


def print_regression(metrics):
    print(f"Проверено изданий: {metrics['n']}")
    print(f"MAE: {metrics['mae']:.2f} стр.")
    print(f"RMSE: {metrics['rmse']:.2f} стр.")
    print(f"Медианная абсолютная ошибка: {metrics['median_ae']:.2f} стр.")
    print(f"90-й процентиль абсолютной ошибки: {metrics['p90_ae']:.2f} стр.")
    print(f"Средняя ошибка со знаком: {metrics['bias']:+.2f} стр.")
    print(f"Ошибка не больше 25 страниц: {metrics['within_25']:.1%}.")
    print(f"Ошибка не больше 50 страниц: {metrics['within_50']:.1%}.")

    if metrics["r2"] is not None:
        print(f"R²: {metrics['r2']:.3f}")


def print_decisions(metrics):
    print(
        f"TN={metrics['tn']}, FP={metrics['fp']}, "
        f"FN={metrics['fn']}, TP={metrics['tp']}"
    )
    print("Точность рекомендаций:", show_ratio(metrics["precision"]))
    print("Полнота для коротких книг:", show_ratio(metrics["recall"]))
    print("Рекомендовано:", metrics["recommended"])
    print("Условная стоимость ошибок:", metrics["cost"])


def plot_final_predictions(test, pred, decisions):
    observed = test["pages"].to_numpy(dtype=float)
    residual = pred - observed

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].scatter(observed, pred, alpha=0.35, s=14)
    bound = max(float(np.max(observed)), float(np.max(pred)))
    axes[0].plot([0, bound], [0, bound], "--", color="darkred")
    axes[0].set_xlabel("Страницы по каталогу")
    axes[0].set_ylabel("Прогноз, страниц")
    axes[0].set_title("Прогноз и правильный ответ")

    axes[1].hist(residual, bins=35, color="teal")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Прогноз минус факт, страниц")
    axes[1].set_title("Распределение ошибок")

    matrix = np.array([
        [decisions["tn"], decisions["fp"]],
        [decisions["fn"], decisions["tp"]],
    ])

    axes[2].imshow(matrix, cmap="Blues")

    for row in range(2):
        for col in range(2):
            axes[2].text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )

    axes[2].set_xticks([0, 1], ["Нет", "Да"])
    axes[2].set_yticks([0, 1], ["Нет", "Да"])
    axes[2].set_xlabel("Система рекомендует")
    axes[2].set_ylabel("Фактически укладывается")
    axes[2].set_title("Решение по бюджету времени")

    save_figure(fig, "02_финальная_оценка.png")


# ============================================================
# Задание 7. Разбор сложных случаев
# ============================================================

def comparable_books(train, row, count=8):
    same_binding = train.loc[train["binding"].eq(row["binding"])].copy()

    if same_binding.empty:
        same_binding = train.copy()

    distance = (same_binding["grams"] - row["grams"]).abs()
    nearest = same_binding.loc[distance.nsmallest(count).index]
    return nearest


def case_hypothesis(row, train):
    neighbours = comparable_books(train, row)
    local_low = float(neighbours["pages"].min())
    local_high = float(neighbours["pages"].max())
    local_median = float(neighbours["pages"].median())

    if row["pages"] > local_high:
        reason = (
            "При похожем весе и переплёте обучающие примеры "
            "содержат меньше страниц. Возможны тонкая бумага "
            "или отличающееся издание."
        )
        check = "Сверить ISBN, формат, вес и страницы именно этого издания."

    elif row["pages"] < local_low:
        reason = (
            "Примеры сходного веса в train длиннее. "
            "Возможны плотная бумага, иллюстрации или тяжёлая обложка."
        )
        check = "Сопоставить размеры книги и тип бумаги по описанию издания."

    elif row["genre"] == "unknown":
        reason = (
            "Каталожный жанр отсутствует. Модель не может "
            "использовать это различие между изданиями."
        )
        check = "Уточнить каталог и сравнить прогноз до и после уточнения жанра."

    elif row["pages"] <= SHORT_LIMIT:
        reason = (
            "Это короткая книга. Регрессионная модель может "
            "сдвигать редкие маленькие значения к обычному объёму."
        )
        check = "Сравнить ошибку короткой подгруппы с ошибкой прочих книг."

    else:
        reason = (
            "Даже среди похожих по весу книг объём заметно различается; "
            "веса и переплёта может быть недостаточно."
        )
        check = "Сравнить формат, наличие иллюстраций и плотность набора."

    return {
        "hypothesis": reason,
        "how_to_check": check,
        "near_min": local_low,
        "near_median": local_median,
        "near_max": local_high,
    }


def analyze_cases(test, predictions, train, count=5):
    section(7, "Пять сложных случаев")

    work = test.copy()
    work["prediction"] = predictions
    work["signed_error"] = work["prediction"] - work["pages"]
    work["absolute_error"] = work["signed_error"].abs()

    worst = (
        work.sort_values("absolute_error", ascending=False)
        .drop_duplicates("group")
        .head(count)
    )

    if len(worst) < count:
        print(f"В выборке только {len(worst)} различных названий.")

    items = []

    for position, (_, row) in enumerate(worst.iterrows(), 1):
        detail = case_hypothesis(row, train)

        print(f"\nСлучай {position}: {row['title']}")
        print(f"Переплёт: {row['binding']}; вес: {row['grams']:.0f} г.")
        print(f"Ожидалось: {row['pages']:.0f} стр.")
        print(f"Предсказано: {row['prediction']:.1f} стр.")
        print(f"Ошибка со знаком: {row['signed_error']:+.1f} стр.")
        print(
            "Диапазон страниц ближайших обучающих примеров: "
            f"{detail['near_min']:.0f}–{detail['near_max']:.0f}."
        )
        print("Возможная причина:", detail["hypothesis"])
        print("Проверка:", detail["how_to_check"])

        items.append({
            "title": str(row["title"]),
            "binding": str(row["binding"]),
            "grams": float(row["grams"]),
            "actual": float(row["pages"]),
            "predicted": float(row["prediction"]),
            "absolute_error": float(row["absolute_error"]),
            **detail,
        })

    return items


# ============================================================
# Задание 8. Объяснение общей зависимости и двух прогнозов
# ============================================================

def negative_page_mae(estimator, frame, target):
    predicted = predict_pages(estimator, frame)
    return -mean_absolute_error(target, predicted)


def global_explanation(model, val):
    section(8, "Важность признаков и объяснение прогнозов")

    # Ограничение объёма влияет только на время интерпретации.
    sample = val.sample(
        n=min(500, len(val)),
        random_state=SEED,
    )

    importance = permutation_importance(
        model,
        sample[FEATURES],
        sample["pages"],
        scoring=negative_page_mae,
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )

    table = pd.DataFrame({
        "feature": FEATURES,
        "increase_mae": importance.importances_mean,
        "std": importance.importances_std,
    }).sort_values("increase_mae", ascending=False)

    print(table.round(3).to_string(index=False))
    print(
        "Значение 10 означает: после перемешивания признака "
        "MAE в среднем выросла на 10 страниц."
    )
    print(
        "Отрицательное значение возможно. "
        "В этой подвыборке перемешивание не ухудшило результат."
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    draw = table.sort_values("increase_mae")

    ax.barh(
        draw["feature"],
        draw["increase_mae"],
        xerr=draw["std"],
        color="steelblue",
    )
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Изменение MAE, страницы")
    ax.set_title("Permutation importance на validation")

    save_figure(fig, "03_важность_признаков.png")
    return table.to_dict(orient="records")


def local_explanations(model, train, val):
    median_weight = float(train["grams"].median())
    common_binding = str(train["binding"].mode().iloc[0])
    common_genre = str(train["genre"].mode().iloc[0])

    sorted_val = val.sort_values("grams")
    positions = sorted({
        int((len(sorted_val) - 1) * 0.25),
        int((len(sorted_val) - 1) * 0.75),
    })

    descriptions = []

    for index in positions:
        original = sorted_val.iloc[[index]].copy()
        base = float(predict_pages(model, original)[0])
        changes = []

        replacements = {
            "grams": median_weight,
            "binding": common_binding,
            "genre": common_genre,
            "title": "",
        }

        print(f"\nЛокальный пример: {original['title'].iloc[0]}")
        print(f"Исходный прогноз: {base:.1f} стр.")

        for feature, replacement in replacements.items():
            modified = original.copy()
            modified[feature] = replacement
            new_pred = float(predict_pages(model, modified)[0])
            delta = new_pred - base

            print(
                f"  Заменили {feature} на {replacement!r}: "
                f"{new_pred:.1f} стр., изменение {delta:+.1f}."
            )

            changes.append({
                "feature": feature,
                "replacement": replacement,
                "prediction": new_pred,
                "delta": delta,
            })

        descriptions.append({
            "title": str(original["title"].iloc[0]),
            "prediction": base,
            "changes": changes,
        })

    print(
        "Это чувствительность прогноза к конкретным заменам, "
        "а не доказательство причинности и не SHAP."
    )
    return descriptions


# ============================================================
# Задание 12. Самостоятельное исследование
# Расположено раньше финального теста намеренно.
# ============================================================

def subgroup_metrics(actual, predictions):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predictions, dtype=float)

    masks = {
        "до 108 включительно": y <= SHORT_LIMIT,
        "109–300": (y > SHORT_LIMIT) & (y <= 300),
        "больше 300": y > 300,
        "вся выборка": np.ones(len(y), dtype=bool),
    }

    result = {}

    for name, mask in masks.items():
        if not np.any(mask):
            result[name] = {"n": 0, "mae": None, "bias": None}
            continue

        error = p[mask] - y[mask]

        result[name] = {
            "n": int(mask.sum()),
            "mae": float(np.abs(error).mean()),
            "bias": float(error.mean()),
        }

    return result


def study_short_books(base_model, train, val):
    section(12, "Самостоятельное исследование: короткие книги")

    print(
        "Гипотеза: увеличение обучающего веса коротких книг "
        "уменьшит MAE для книг объёмом до 108 страниц."
    )
    print(
        "Меняется только вес обучающих примеров. "
        "Алгоритм, разбиение и набор признаков остаются прежними."
    )

    short_mask = train["pages"].le(SHORT_LIMIT)
    weights = np.where(short_mask, 3.0, 1.0)

    candidate = clone(base_model)
    last_step = candidate.steps[-1][0]

    candidate.fit(
        train[FEATURES],
        train["pages"],
        **{f"{last_step}__sample_weight": weights},
    )

    before_pred = predict_pages(base_model, val)
    after_pred = predict_pages(candidate, val)

    before = subgroup_metrics(val["pages"], before_pred)
    after = subgroup_metrics(val["pages"], after_pred)

    records = []

    for group in before:
        left = before[group]
        right = after[group]

        records.append({
            "group": group,
            "n": left["n"],
            "mae_before": left["mae"],
            "mae_after": right["mae"],
            "bias_before": left["bias"],
            "bias_after": right["bias"],
        })

    table = pd.DataFrame(records)
    print(table.round(2).to_string(index=False))

    key = "до 108 включительно"

    if before[key]["n"] == 0:
        verdict = "На validation нет коротких книг: гипотезу оценить нельзя."
    elif after[key]["mae"] < before[key]["mae"]:
        verdict = "На validation взвешивание уменьшило MAE коротких книг."
    else:
        verdict = "На validation гипотеза о снижении MAE коротких книг не подтвердилась."

    print(verdict)
    print(
        "Исследовательская модель не подменяет автоматически "
        "победителя основного сравнения."
    )

    plot_table = table.dropna(subset=["mae_before", "mae_after"])

    if not plot_table.empty:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        plot_table.set_index("group")[["mae_before", "mae_after"]].plot.bar(
            ax=ax,
            rot=15,
        )
        ax.set_xlabel("")
        ax.set_ylabel("MAE, страниц")
        ax.set_title("Влияние веса обучающих примеров")
        ax.legend(["Обычное обучение", "Увеличен вес коротких книг"])
        save_figure(fig, "04_исследование_коротких_книг.png")

    return {
        "weight_for_short": 3.0,
        "train_short_count": int(short_mask.sum()),
        "groups": records,
        "conclusion": verdict,
    }


# ============================================================
# Задание 13. Независимая проверка стоимости ошибок
# ============================================================

def choose_policy(actual, predictions):
    section(13, "Стоимость ошибочной рекомендации")

    print(f"Пропуск подходящей книги: {COST_FN} условная единица.")
    print(f"Рекомендация слишком длинной книги: {COST_FP} условные единицы.")
    print("Подбор запаса проводится только на validation.")

    rows = []

    for margin in MARGIN_GRID:
        values = decision_metrics(
            actual,
            predictions,
            limit=SHORT_LIMIT,
            margin=margin,
        )

        rows.append(values)

    table = pd.DataFrame(rows)

    # При равной стоимости выбираем меньший запас:
    # не усложняем правило без выигрыша на validation.
    ordered = table.sort_values(["cost", "margin"])
    chosen = int(ordered.iloc[0]["margin"])

    print(
        table[
            ["margin", "recommended", "fp", "fn", "tp", "cost"]
        ].to_string(index=False)
    )

    print(f"Зафиксированный запас: {chosen} стр.")

    if int(ordered.iloc[0]["recommended"]) == 0:
        print(
            "Важное ограничение: при выбранной цене ошибок "
            "на validation правило не рекомендовало ни одной книги."
        )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(table["margin"], table["cost"], marker="o")
    ax.axvline(chosen, linestyle="--", color="darkred")
    ax.set_xlabel("Запас для прогнозируемого объёма, страниц")
    ax.set_ylabel("Условная стоимость ошибок")
    ax.set_title("Подбор правила на validation")

    save_figure(fig, "05_стоимость_ошибок.png")

    return chosen, rows


# ============================================================
# Задание 9. Настоящая система рекомендаций
# ============================================================

@dataclass(frozen=True)
class ReaderQuery:
    genre: str
    hours: float
    speed: float
    top: int
GENRE_ALIASES = {
    "детектив": "mystery",
    "детективы": "mystery",
    "детективный роман": "mystery",
    "роман": "fiction",
    "романы": "fiction",
    "художественная литература": "fiction",
    "любовный роман": "romance",
    "фэнтези": "fantasy",
    "триллер": "thriller",
    "история": "history",
    "биография": "biography",
    "все": "*",
    "все жанры": "*",
    "любой": "*",
}

def make_query(genre, hours, speed, top=DEFAULT_TOP):
    entered_genre = " ".join(str(genre).casefold().split())
    clean_genre = GENRE_ALIASES.get(entered_genre, entered_genre)

    if not clean_genre:
        raise ValueError("Жанр не должен быть пустым. Для всех жанров введи *.")

    return ReaderQuery(
        genre=clean_genre,
        hours=positive_input(hours, "Время в часах"),
        speed=positive_input(speed, "Скорость чтения"),
        top=read_top(top),
    )


def prepare_search_catalog(printed, model):
    result = printed.copy()

    if "authors" not in result.columns:
        result["authors"] = ""

    result["authors"] = result["authors"].fillna("").astype(str)
    result["effective_pages"] = result["pages"].astype(float)
    result["page_source"] = "нет данных"

    known = result["pages"].notna()
    can_estimate = ~known & result["grams"].notna()

    result.loc[known, "page_source"] = "каталог"

    if can_estimate.any():
        values = predict_pages(model, result.loc[can_estimate])
        result.loc[can_estimate, "effective_pages"] = values
        result.loc[can_estimate, "page_source"] = "прогноз ML"

    result["author_key"] = (
        result["authors"]
        .str.casefold()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Если страницы были известны, модель не должна их заменить.
    if not np.allclose(
        result.loc[known, "effective_pages"],
        result.loc[known, "pages"],
    ):
        raise AssertionError("Модель заменила известный объём.")

    return result


def select_books(search_catalog, query, margin=0):
    limit = page_budget(query.hours, query.speed)

    if margin < 0 or not np.isfinite(margin):
        raise ValueError("Запас должен быть конечным и неотрицательным.")

    work = search_catalog.loc[
        search_catalog["effective_pages"].notna()
    ].copy()

    if query.genre != "*":
        work = work.loc[work["genre"].eq(query.genre)].copy()

    predicted = work["page_source"].eq("прогноз ML")

    # Запас изучался только для бюджета 108 страниц.
    # Не переносим его молча на произвольный запрос.
    applicable_margin = (
        float(margin)
        if np.isclose(limit, SHORT_LIMIT, rtol=0, atol=1e-8)
        else 0.0
    )

    work["margin_used"] = np.where(predicted, applicable_margin, 0.0)
    work["selection_pages"] = work["effective_pages"] + work["margin_used"]

    work = work.loc[work["selection_pages"].le(limit)].copy()

    work["minutes"] = (
        work["effective_pages"] * WORDS_PER_PAGE / query.speed
    )

    work["priority"] = np.where(
        work["page_source"].eq("каталог"),
        0,
        1,
    )

    # Сначала записи с известным объёмом.
    # Внутри группы — книги, наиболее близкие к доступному времени.
    work = work.sort_values(
        ["priority", "minutes", "title", "authors"],
        ascending=[True, False, True, True],
        kind="stable",
    )

    work = work.drop_duplicates(["group", "author_key"])
    return work.head(query.top).copy()


def display_recommendations(rows, query):
    limit = page_budget(query.hours, query.speed)

    print()
    print(f"Жанр: {query.genre}")
    print(f"Доступно: {query.hours:g} ч.")
    print(f"Скорость: {query.speed:g} слов/мин.")
    print(f"Лимит: {limit:.1f} страницы.")
    print("Расчёт основан на допущении 250 слов на страницу.")

    if rows.empty:
        print("Подходящих книг не найдено.")
        return

    for position, (_, row) in enumerate(rows.iterrows(), 1):
        print(f"\n{position}. {row['title']}")

        if row["authors"]:
            print("   Автор:", row["authors"])

        print("   Жанр по каталогу:", row["genre"])
        print("   Переплёт:", row["binding"])
        print(
            f"   Объём: {row['effective_pages']:.1f} стр. "
            f"Источник: {row['page_source']}."
        )
        print("   Оценка времени:", duration_text(row["minutes"]))

        if row["margin_used"] > 0:
            print(f"   Запас при отборе: {row['margin_used']:.0f} стр.")


def run_console(search_catalog, margin):
    section(9, "Интерактивный подбор книги")

    genres = sorted(
        str(g) for g in search_catalog["genre"].dropna().unique()
        if g != "unknown"
    )

    print("Команды: поиск, жанры, пример, выход.")
    print("Для поиска по всем жанрам введи *.")

    while True:
        try:
            command = input("\nКоманда: ").strip().casefold()

            if command in {"выход", "exit", "q", "0"}:
                print("Работа с каталогом завершена.")
                break

            if command == "жанры":
                print("Жанры из каталога:")
                print(", ".join(genres))

                print("\nМожно вводить по-русски:")
                for alias, label in GENRE_ALIASES.items():
                    if label in genres:
                        print(f"  {alias} → {label}")

                print("\n«Роман» ищет по широкой категории fiction.")
                print("Для поиска без ограничения по жанру введи *.")
                continue

            if command == "пример":
                query = make_query("mystery", 3, 150, 5)

            elif command == "поиск":
                genre = input("Жанр или *: ")
                hours = input("Доступное время в часах: ")
                speed = input("Скорость, слов в минуту: ")
                top = input("Количество книг [5]: ").strip() or "5"

                query = make_query(
                    genre=genre,
                    hours=hours,
                    speed=speed,
                    top=top,
                )

            else:
                print("Доступны команды: поиск, жанры, пример, выход.")
                continue

            rows = select_books(search_catalog, query, margin)
            display_recommendations(rows, query)

        except ValueError as error:
            print("Запрос не выполнен:", error)

        except (EOFError, KeyboardInterrupt):
            print("\nИнтерактивный режим завершён.")
            break


# ============================================================
# Задание 10. Проверки поведения системы
# Используем маленький контролируемый каталог.
# Он не участвует в обучении и не заменяет реальные результаты.
# ============================================================

def test_catalog():
    records = [
        {
            "title": "Exactly on time",
            "group": "exactly on time",
            "authors": "A",
            "author_key": "a",
            "genre": "mystery",
            "binding": "paperback",
            "effective_pages": 108.0,
            "page_source": "каталог",
        },
        {
            "title": "One page too long",
            "group": "one page too long",
            "authors": "B",
            "author_key": "b",
            "genre": "mystery",
            "binding": "hardcover",
            "effective_pages": 109.0,
            "page_source": "каталог",
        },
        {
            "title": "Estimated short",
            "group": "estimated short",
            "authors": "C",
            "author_key": "c",
            "genre": "mystery",
            "binding": "paperback",
            "effective_pages": 106.0,
            "page_source": "прогноз ML",
        },
        {
            "title": "Another genre",
            "group": "another genre",
            "authors": "D",
            "author_key": "d",
            "genre": "history",
            "binding": "hardcover",
            "effective_pages": 80.0,
            "page_source": "каталог",
        },
        {
            "title": "Unknown volume",
            "group": "unknown volume",
            "authors": "E",
            "author_key": "e",
            "genre": "mystery",
            "binding": "paperback",
            "effective_pages": np.nan,
            "page_source": "нет данных",
        },
        {
            "title": "Exactly on time",
            "group": "exactly on time",
            "authors": "A",
            "author_key": "a",
            "genre": "mystery",
            "binding": "hardcover",
            "effective_pages": 100.0,
            "page_source": "каталог",
        },
    ]

    return pd.DataFrame(records)


def rejects_value(function):
    try:
        function()
    except ValueError:
        return True
    return False


def run_system_tests():
    section(10, "Функциональные тесты")

    fixture = test_catalog()
    query = make_query("mystery", 3, 150, 5)

    regular = select_books(fixture, query, margin=0)
    careful = select_books(fixture, query, margin=5)
    titles = regular["title"].tolist()

    def find(genre="mystery", hours=3, speed=150, top=5, margin=0):
        test_query = make_query(genre, hours, speed, top)
        return select_books(fixture, test_query, margin)

    checks = [
        (
            "Обычный",
            "Три часа дают лимит 108 страниц",
            lambda: page_budget(3, 150) == 108,
        ),
        (
            "Обычный",
            "108 страниц при 150 слов/мин — ровно 180 минут",
            lambda: minutes_for_pages(108, 150) == 180,
        ),
        (
            "Обычный",
            "Корректный жанр с пробелами и другим регистром",
            lambda: make_query("  Mystery ", 3, 150).genre == "mystery",
        ),
        (
            "Обычный",
            "Дробное время с запятой",
            lambda: make_query("history", "1,5", 150).hours == 1.5,
        ),
        (
            "Обычный",
            "Источник объёма отображается для каждой рекомендации",
            lambda: regular["page_source"].isin(["каталог", "прогноз ML"]).all(),
        ),
        (
            "Обычный",
            "Приоритет получает известное число страниц",
            lambda: regular.iloc[0]["page_source"] == "каталог",
        ),
        (
            "Граничный",
            "Книга ровно на лимите включается",
            lambda: "Exactly on time" in titles,
        ),
        (
            "Граничный",
            "Книга на одну страницу длиннее исключается",
            lambda: "One page too long" not in titles,
        ),
        (
            "Граничный",
            "Издания одного автора не повторяются в выдаче",
            lambda: titles.count("Exactly on time") == 1,
        ),
        (
            "Граничный",
            "Книга без объёма не рекомендуется",
            lambda: "Unknown volume" not in titles,
        ),
        (
            "Граничный",
            "Без запаса ML-книга на 106 страниц проходит",
            lambda: "Estimated short" in titles,
        ),
        (
            "Граничный",
            "При запасе 5 страниц ML-книга на 106 страниц не проходит",
            lambda: "Estimated short" not in careful["title"].tolist(),
        ),
        (
            "Граничный",
            "Запас не наказывается для известного объёма",
            lambda: "Exactly on time" in careful["title"].tolist(),
        ),
        (
            "Граничный",
            "Ограничение количества рекомендаций соблюдается",
            lambda: len(find(top=1)) == 1,
        ),
        (
            "Граничный",
            "Поиск по всем жанрам включает history",
            lambda: "history" in find(genre="*")["genre"].tolist(),
        ),
        (
            "Граничный",
            "Другой жанр не проходит фильтр mystery",
            lambda: "Another genre" not in titles,
        ),
        (
            "Граничный",
            "Неизвестный жанр даёт пустую выдачу",
            lambda: find(genre="nonexistent genre").empty,
        ),
        (
            "Граничный",
            "При другом лимите не применяется запас, изученный для 108 страниц",
            lambda: find(hours=4, margin=30)["margin_used"].eq(0).all(),
        ),
        (
            "Некорректный",
            "Нулевое время отклоняется",
            lambda: rejects_value(lambda: make_query("mystery", 0, 150)),
        ),
        (
            "Некорректный",
            "Отрицательная скорость отклоняется",
            lambda: rejects_value(lambda: make_query("mystery", 3, -1)),
        ),
        (
            "Некорректный",
            "Текст вместо числа отклоняется",
            lambda: rejects_value(lambda: make_query("mystery", "три", 150)),
        ),
        (
            "Некорректный",
            "NaN не принимается за время",
            lambda: rejects_value(lambda: make_query("mystery", "NaN", 150)),
        ),
        (
            "Некорректный",
            "Бесконечная скорость отклоняется",
            lambda: rejects_value(lambda: make_query("mystery", 3, "inf")),
        ),
        (
            "Некорректный",
            "Пустой жанр отклоняется",
            lambda: rejects_value(lambda: make_query(" ", 3, 150)),
        ),
        (
            "Некорректный",
            "Дробное количество книг отклоняется",
            lambda: rejects_value(lambda: read_top("2.5")),
        ),
        (
            "Некорректный",
            "Запрос больше 50 книг отклоняется",
            lambda: rejects_value(lambda: read_top(51)),
        ),
    ]

    outcomes = []

    for number, (kind, description, check) in enumerate(checks, 1):
        try:
            passed = bool(check())
            actual = "условие выполнено" if passed else "условие не выполнено"

        except Exception as error:
            # В тестовом стенде фиксируем исключение как провал теста.
            # В обучении таким способом ошибки не подавляются.
            passed = False
            actual = f"{type(error).__name__}: {error}"

        outcomes.append({
            "number": number,
            "kind": kind,
            "expected": description,
            "actual": actual,
            "passed": passed,
        })

        status = "PASS" if passed else "FAIL"
        print(f"{number:02d}. {status} | {kind} | {description}")

    total_ok = sum(item["passed"] for item in outcomes)
    print(f"\nУспешно: {total_ok} из {len(outcomes)}.")

    if total_ok != len(outcomes):
        failed = [item["number"] for item in outcomes if not item["passed"]]
        raise AssertionError(f"Не прошли тесты: {failed}")

    return outcomes


# ============================================================
# Дополнительная проверка устойчивости: ошибки исходного веса
# ============================================================

def study_weight_noise(model, val):
    section("10Б", "Устойчивость к погрешности веса")

    rng = np.random.default_rng(SEED)

    # Один и тот же вектор случайных отклонений на всех уровнях.
    # Поэтому сравнивается интенсивность, а не новая реализация шума.
    direction = rng.normal(0.0, 1.0, len(val))
    levels = [0.0, 0.02, 0.05, 0.10, 0.20]
    rows = []

    for level in levels:
        modified = val[FEATURES].copy()
        original = modified["grams"].to_numpy(dtype=float)

        modified["grams"] = np.maximum(
            1.0,
            original * (1.0 + level * direction),
        )

        predicted = predict_pages(model, modified)
        metrics = regression_metrics(val["pages"], predicted)

        rows.append({
            "relative_noise": level,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
        })

    table = pd.DataFrame(rows)
    table["mae_change"] = table["mae"] - table.iloc[0]["mae"]

    print(table.round(3).to_string(index=False))
    print("Шум 0.10 — относительное стандартное отклонение 10%, а не 0.1 грамма.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(100 * table["relative_noise"], table["mae"], marker="o")
    ax.set_xlabel("Стандартное отклонение ошибки веса, %")
    ax.set_ylabel("MAE, страниц")
    ax.set_title("Чувствительность модели к погрешности веса")

    save_figure(fig, "06_устойчивость_к_шуму.png")
    return table.to_dict(orient="records")


# ============================================================
# Задание 11. Сохранение и проверка воспроизводимости
# ============================================================

def persist_model(model, best_id, margin, train, val):
    section(11, "Сохранение и повторная загрузка")

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    bundle = {
        "model": model,
        "model_id": best_id,
        "features": list(FEATURES),
        "words_per_page": WORDS_PER_PAGE,
        "policy_limit": SHORT_LIMIT,
        "margin": int(margin),
        "seed": SEED,
        "train_rows": len(train),
        "dataset_sha256": fingerprint(CSV_PATH),
        "versions": versions,
    }

    joblib.dump(bundle, MODEL_PATH, compress=3)

    # Загружаем только собственный, только что записанный файл.
    restored = joblib.load(MODEL_PATH)
    sample = val.head(min(20, len(val)))

    before = predict_pages(model, sample)
    after = predict_pages(restored["model"], sample)

    np.testing.assert_allclose(
        before,
        after,
        rtol=1e-10,
        atol=1e-10,
        err_msg="После сохранения прогнозы изменились.",
    )

    if restored["features"] != FEATURES:
        raise AssertionError("Изменился контракт входных признаков.")

    if restored["margin"] != margin:
        raise AssertionError("Сохранённое правило отбора не совпало.")

    print("Модель и предобработка сохранены вместе.")
    print("Прогнозы до и после загрузки совпадают.")
    print("Проверено записей:", len(sample))
    print("SHA-256 датасета:", bundle["dataset_sha256"])
    print("Версии:", versions)

    metadata = {
        "versions": versions,
        "dataset_sha256": bundle["dataset_sha256"],
        "model_id": best_id,
        "checked_predictions": int(len(sample)),
        "max_reload_difference": float(np.max(np.abs(before - after))),
    }

    return restored, metadata


# ============================================================
# Итоговый отчёт: численные выводы вместо заготовок
# ============================================================

def save_summary(
    model_id,
    audit,
    split_info,
    validation,
    final,
    usual_policy,
    selected_policy,
    study,
    tests,
    margin,
):
    section("Итог", "Выводы для отчёта")

    passed = sum(row["passed"] for row in tests)

    lines = [
        "1. Система подбирает печатные книги для читателя с ограниченным временем.",
        (
            "2. В обработанной части каталога "
            f"{audit['Печатных записей']} записей печатных изданий."
        ),
        (
            "3. Для "
            f"{audit['Вес есть, страниц нет']} записей страницы неизвестны, "
            "но исходный вес позволяет рассчитать прогноз."
        ),
        (
            "4. В обучении использовано "
            f"{split_info['train']['rows']} записей; нормализованные "
            "названия не пересекаются между train, validation и test."
        ),
        (
            f"5. По MAE на validation выбрана конфигурация {model_id}; "
            f"её ошибка составила {validation['mae']:.2f} страницы."
        ),
        (
            f"6. На финальном тесте MAE равна {final['mae']:.2f}, "
            f"а RMSE — {final['rmse']:.2f} страницы."
        ),
        (
            "7. В пределах ошибки 25 страниц оказались "
            f"{final['within_25']:.1%} тестовых прогнозов."
        ),
        (
            f"8. При лимите {SHORT_LIMIT} страниц обычное правило "
            f"ошибочно рекомендовало {usual_policy['fp']} слишком длинных книг."
        ),
        (
            f"9. Выбранный на validation запас равен {margin} стр.; "
            f"его тестовая стоимость ошибок — {selected_policy['cost']} "
            f"против {usual_policy['cost']} у правила без запаса."
        ),
        "10. " + study["conclusion"],
        (
            f"11. Функциональные проверки: {passed} из {len(tests)} пройдены; "
            "среди них есть нормальные, граничные и некорректные запросы."
        ),
        (
            "12. При наличии каталожного объёма система использует его напрямую; "
            "в прогнозе нуждаются только записи с неизвестным числом страниц."
        ),
        (
            "13. Время чтения является оценкой: число слов на странице "
            "и фактическая скорость читателя могут отличаться от принятых."
        ),
        (
            "14. Метрики получены на книгах с известным весом и объёмом; "
            "на книгах с пропущенным объёмом качество может отличаться."
        ),
        (
            "15. Каталожный жанр не является гарантией правильной разметки; "
            "предположения о жанре не выдаются за проверенные сведения."
        ),
    ]

    for line in lines:
        print(line)

    SUMMARY_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return lines


# ============================================================
# Выполнение программы сверху вниз. Блока main нет.
# ============================================================

print_passport()

printed, catalog = load_catalog()

# Критическое исправление по сравнению с ранними версиями:
# split_books получает не полный catalog, а только пригодные строки.
books_for_ml = printed.loc[
    printed["pages"].notna()
    & printed["grams"].notna()
].copy()

if books_for_ml["group"].nunique() < 10:
    raise ValueError(
        "Слишком мало различных названий с известными весом и объёмом "
        "для содержательного разбиения на три выборки."
    )

audit_result = audit_catalog(printed)

train, val, test = split_books(books_for_ml)
split_result = audit_groups(train, val, test)

# Функция из заданий 1–5 показывает три исходных графика.
# Если PyCharm открыл отдельное окно, закрой его для продолжения.
show_eda(train)
plot_training_profile(train)

# Четыре конфигурации A–D и три контролируемых сравнения.
best_model, best_id = run_experiments(train, val)

# На этом этапе test ещё не оценивался.
val_prediction = predict_pages(best_model, val)
val_result = regression_metrics(val["pages"], val_prediction)

study_result = study_short_books(
    base_model=best_model,
    train=train,
    val=val,
)

chosen_margin, policy_grid = choose_policy(
    actual=val["pages"],
    predictions=val_prediction,
)

importance_result = global_explanation(best_model, val)
local_result = local_explanations(best_model, train, val)
noise_result = study_weight_noise(best_model, val)

test_outcomes = run_system_tests()

restored_bundle, reproduction = persist_model(
    model=best_model,
    best_id=best_id,
    margin=chosen_margin,
    train=train,
    val=val,
)

# С этого места модель и политика фиксированы.
# В финальную оценку передаётся именно восстановленная модель:
# та же версия затем работает в пользовательском интерфейсе.
final_model = restored_bundle["model"]

section(6, "Однократная финальная оценка на test")

# Один вызов predict на финальной выборке.
# Матрица, графики и анализ примеров используют один массив.
test_prediction = predict_pages(final_model, test)
final_result = regression_metrics(test["pages"], test_prediction)

print_regression(final_result)

standard_decisions = decision_metrics(
    actual=test["pages"],
    predicted=test_prediction,
    limit=SHORT_LIMIT,
    margin=0,
)

chosen_decisions = decision_metrics(
    actual=test["pages"],
    predicted=test_prediction,
    limit=SHORT_LIMIT,
    margin=chosen_margin,
)

print("\nОбычное правило: прогноз не больше лимита.")
print_decisions(standard_decisions)

print("\nПравило с запасом, выбранным на validation.")
print_decisions(chosen_decisions)

plot_final_predictions(
    test=test,
    pred=test_prediction,
    decisions=chosen_decisions,
)

case_result = analyze_cases(
    test=test,
    predictions=test_prediction,
    train=train,
    count=5,
)

search_catalog = prepare_search_catalog(
    printed=printed,
    model=final_model,
)

section("9А", "Демонстрационный запрос без ручного ввода")

example_query = make_query(
    genre="mystery",
    hours=DEFAULT_HOURS,
    speed=DEFAULT_SPEED,
    top=DEFAULT_TOP,
)

example_rows = select_books(
    search_catalog=search_catalog,
    query=example_query,
    margin=chosen_margin,
)

display_recommendations(example_rows, example_query)

summary = save_summary(
    model_id=best_id,
    audit=audit_result,
    split_info=split_result,
    validation=val_result,
    final=final_result,
    usual_policy=standard_decisions,
    selected_policy=chosen_decisions,
    study=study_result,
    tests=test_outcomes,
    margin=chosen_margin,
)

report = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "task": "Прогноз числа страниц и подбор книги по времени",
    "dataset_file": CSV_PATH.name,
    "seed": SEED,
    "audit": audit_result,
    "split": split_result,
    "best_model": best_id,
    "validation": val_result,
    "final_test": final_result,
    "decision_without_margin": standard_decisions,
    "decision_with_margin": chosen_decisions,
    "margin_validation_grid": policy_grid,
    "error_cases": case_result,
    "global_importance": importance_result,
    "local_explanations": local_result,
    "short_book_research": study_result,
    "noise_research": noise_result,
    "functional_tests": test_outcomes,
    "reproducibility": reproduction,
    "conclusions": summary,
}

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ),
    encoding="utf-8",
)

source_path = Path(__file__).resolve()
source_lines = source_path.read_text(encoding="utf-8-sig").splitlines()

print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ")
print("Папка:", RESULT_DIR)
print("Модель:", MODEL_PATH.name)
print("Численные результаты:", REPORT_PATH.name)
print("Выводы для отчёта:", SUMMARY_PATH.name)
print("Графики:", FIGURE_DIR)
print(f"Физических строк в {source_path.name}: {len(source_lines)}")
print("Исходный CSV не изменялся.")

if RUN_INTERACTIVE:
    run_console(
        search_catalog=search_catalog,
        margin=chosen_margin,
    )