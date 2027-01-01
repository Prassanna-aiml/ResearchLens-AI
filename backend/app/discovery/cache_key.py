import hashlib
import json

from app.discovery.query_builder import ArxivQueryBuilder
from app.models.discovery import ResearchSearchRequest


class ResearchCacheKey:
    """Build deterministic keys from validated search parameters."""

    @staticmethod
    def build(request: ResearchSearchRequest) -> str:
        params = ArxivQueryBuilder.build_params(request)

        canonical = json.dumps(
            {
                "provider": "arxiv",
                "schema_version": 1,
                "params": params,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
