"""
Interfaz de inferencia intercambiable para el MVP.
Normaliza automáticamente nombres de columnas (ej. ANTIGÜEDAD_SF -> ANTIGUEDAD_SF).

Cuando entrenes el modelo CRED final (152 variables), solo reemplaza el archivo .joblib
y agrega tu función de feature engineering dentro de `_prepare_features`.

Uso rápido:
    python predict_mvp.py --input sample_input.csv --output predicciones.csv
"""
import argparse
import unicodedata
import joblib
import pandas as pd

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
        c = "".join(
            ch for ch in unicodedata.normalize("NFKD", c)
            if not unicodedata.combining(ch)
        )
        new_cols.append(c)
    data.columns = new_cols
    return data


class CredModelService:
    def __init__(self, model_path: str = "modelo_mvp_baseline.joblib"):
        self.model = joblib.load(model_path)

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = normalize_columns(df)
        if "NIVEL_EDUCATIVO" in data.columns:
            data["NIVEL_EDUCATIVO"] = data["NIVEL_EDUCATIVO"].replace({"TÃ©cnica": "Técnica"})

        # ------------------------------------------------------------------
        # PUNTO DE INTERCAMBIO PARA EL MODELO FINAL (152 VARIABLES):
        # Cuando cambies al modelo CRED completo, llama aquí a tu pipeline
        # que genera las 105 variables (dominio bancario + panel 1M + peer-group).
        # ------------------------------------------------------------------
        return data

    def predict_ranking(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare_features(df)
        probs = self.model.predict_proba(X)[:, 1]

        out = pd.DataFrame({
            "ID_REGISTRO": X["ID_REGISTRO"] if "ID_REGISTRO" in X.columns else range(len(X)),
            "FECHA": X["FECHA"] if "FECHA" in X.columns else None,
            "PROB_TARGET": probs.round(6),
        })
        out["PRIORIDAD"] = pd.cut(
            out["PROB_TARGET"],
            bins=[-0.01, 0.30, 0.60, 1.01],
            labels=["Baja", "Media", "Alta"],
        )
        return out.sort_values("PROB_TARGET", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="modelo_mvp_baseline.joblib")
    parser.add_argument("--input", default="sample_input.csv")
    parser.add_argument("--output", default="predicciones_mvp.csv")
    args = parser.parse_args()

    df_in = pd.read_csv(args.input, na_values=["NA", ""])
    service = CredModelService(args.model)
    result = service.predict_ranking(df_in)
    result.to_csv(args.output, index=False)
    print(result.head(10).to_string(index=False))
    print(f"\n[OK] Predicciones guardadas en: {args.output}")


if __name__ == "__main__":
    main()
