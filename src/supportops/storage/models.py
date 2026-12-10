from pydantic import BaseModel, FiniteFloat

from supportops.ingestion.models import Chunk


class SearchHit(BaseModel):
    chunk: Chunk
    distance: FiniteFloat
