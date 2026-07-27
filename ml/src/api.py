from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .pipeline import recommend
from .preprocessing import engineer_features, load_data

app = FastAPI(title="ML Recommendations API — Sistema Híbrido")

_valid_ids: set = None


def _get_valid_ids() -> set:
    global _valid_ids
    if _valid_ids is None:
        df = engineer_features(load_data())
        _valid_ids = set(df.index)
    return _valid_ids


class RecommendationRequest(BaseModel):
    cartProductIds: list[str]
    topN: int = 5


@app.post("/recommendations/ml")
def get_recommendations(body: RecommendationRequest):
    if not body.cartProductIds:
        raise HTTPException(status_code=400, detail="cartProductIds não pode ser vazio.")

    valid_ids = _get_valid_ids()
    unknown = [pid for pid in body.cartProductIds if pid not in valid_ids]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"IDs não encontrados no dataset: {unknown}",
        )

    try:
        result = recommend(body.cartProductIds, top_n=body.topN)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return result
