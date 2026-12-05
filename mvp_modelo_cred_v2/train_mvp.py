"""
Entrenamiento del modelo baseline MVP (estructura base de 47 predictores).
Normaliza automáticamente nombres de columnas (ej. ANTIGÜEDAD_SF -> ANTIGUEDAD_SF).

Uso:
    python train_mvp.py --input libro_estructura.xlsx --output modelo_mvp_baseline.joblib
"""
import argparse
import io
import unicodedata
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ID_COLS = ["ID_REGISTRO", "FECHA"]
TARGET_COL = "TARGET"
CAT_COLS = [
    "PEOR_CALIFICACION_RCC_ULT12M",
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
]

COLUMN_ALIASES = {
    "ANTIGÜEDAD_SF": "ANTIGUEDAD_SF",
    "ANTIGÃœEDAD_SF": "ANTIGUEDAD_SF",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    new_cols = []
    for col in data.columns:
        c = str(col).strip()
        c = COLUMN_ALIASES.get(c, c)
        # Eliminar diéresis y tildes en nombres de columnas por seguridad
        c = "".join(
            ch for ch in unicodedata.normalize("NFKD", c)
            if not unicodedata.combining(ch)
        )
        new_cols.append(c)
    data.columns = new_cols
    return data


def load_data(path: str) -> pd.DataFrame:
    if path.endswith(".xlsx"):
        raw = pd.read_excel(path, header=None)
        if raw.shape[1] == 1:
            csv_text = "\n".join(raw[0].astype(str).tolist())
            df = pd.read_csv(io.StringIO(csv_text), na_values=["NA", ""])
        else:
            df = pd.read_excel(path, na_values=["NA", ""])
    else:
        df = pd.read_csv(path, na_values=["NA", ""])

    df = normalize_columns(df)

    if "NIVEL_EDUCATIVO" in df.columns:
        df["NIVEL_EDUCATIVO"] = df["NIVEL_EDUCATIVO"].replace({"TÃ©cnica": "Técnica"})
    return df


def build_pipeline(num_cols: list, cat_cols: list) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=5,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="libro_estructura.xlsx")
    parser.add_argument("--output", default="modelo_mvp_baseline.joblib")
    args = parser.parse_args()

    df = load_data(args.input)
    feature_cols = [c for c in df.columns if c not in ID_COLS + [TARGET_COL]]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]

    X = df[feature_cols]
    y = df[TARGET_COL].astype(int).values

    pipeline = build_pipeline(num_cols, CAT_COLS)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    print(f"[CV 5-Fold] ROC-AUC: {roc_auc_score(y, oof):.4f}")

    pipeline.fit(X, y)
    joblib.dump(pipeline, args.output)
    print(f"[OK] Modelo guardado en: {args.output}")


if __name__ == "__main__":
    main()
