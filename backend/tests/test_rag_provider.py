from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from app.services.rag_provider import RAGServiceProvider


def test_provider_lazy_initialization():
    provider = RAGServiceProvider()

    assert provider._service is None


def test_service_created_on_first_request():
    provider = RAGServiceProvider()

    with patch(
        "app.services.rag_provider.RAGService"
    ) as constructor:

        service = provider.get_service()

        assert service is constructor.return_value
        constructor.assert_called_once()


def test_service_reused():
    provider = RAGServiceProvider()

    with patch(
        "app.services.rag_provider.RAGService"
    ) as constructor:

        first = provider.get_service()
        second = provider.get_service()

        assert first is second
        constructor.assert_called_once()


def test_concurrent_requests_share_service():
    provider = RAGServiceProvider()

    with patch(
        "app.services.rag_provider.RAGService"
    ) as constructor:

        with ThreadPoolExecutor(max_workers=8) as executor:
            services = list(
                executor.map(
                    lambda _: provider.get_service(),
                    range(32),
                )
            )

        assert all(
            service is services[0]
            for service in services
        )

        constructor.assert_called_once()


def test_independent_providers():
    first = RAGServiceProvider()
    second = RAGServiceProvider()

    assert first is not second
    assert first._lock is not second._lock


def test_initialization_failure_can_be_retried():
    provider = RAGServiceProvider()

    with patch(
        "app.services.rag_provider.RAGService"
    ) as constructor:

        constructor.side_effect = RuntimeError(
            "Initialization failed"
        )

        with pytest.raises(
            RuntimeError,
            match="Initialization failed",
        ):
            provider.get_service()

        assert provider._service is None

        constructor.side_effect = None

        service = provider.get_service()

        assert service is constructor.return_value
        assert constructor.call_count == 2
