import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa

from .pii import contains_pii

reviews_schema = pa.DataFrameSchema(
    {
        "review_id": pa.Column(str, unique=True),
        "at": pa.Column("datetime64[ns]"),
        "score": pa.Column(int, pa.Check.isin([1, 2, 3, 4, 5])),
        "text": pa.Column(str, nullable=True),
        "thumbs_up": pa.Column(int, pa.Check.ge(0)),
    },
    strict=False,
    coerce=True,
)


def labels_schema(categories: list[str]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "review_id": pa.Column(str, unique=True),
            "label": pa.Column(str, pa.Check.isin(categories)),
        },
        strict=False,
    )


def validate_reviews(df: pd.DataFrame) -> pd.DataFrame:
    df = reviews_schema.validate(df)
    leaked = df["text"].map(contains_pii).sum()
    if leaked:
        raise ValueError(f"{leaked} review masih mengandung data pribadi yang belum disamarkan")
    return df
