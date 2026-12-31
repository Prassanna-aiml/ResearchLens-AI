from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from app.services.multimodal_rag_provider import (
    MultimodalRAGServiceProvider,
)

FACTORY_PATH = (
    "app.services.multimodal_rag_provider."
    "MultimodalRAGService"
)


def test_provider_lazy_initialization():
    with patch(FACTORY_PATH) as factory:
        MultimodalRAGServiceProvider()
        factory.assert_not_called()


def test_service_created_on_first_request():
    with patch(FACTORY_PATH) as factory:
        provider = MultimodalRAGServiceProvider()

        service = provider.get_service()

        factory.assert_called_once_with()
        assert service is factory.return_value


def test_service_reused():
    with patch(FACTORY_PATH) as factory:
        provider = MultimodalRAGServiceProvider()

        first = provider.get_service()
        second = provider.get_service()

        assert first is second
        factory.assert_called_once()


def test_concurrent_requests_share_service():
    with patch(FACTORY_PATH) as factory:
        provider = MultimodalRAGServiceProvider()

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

        factory.assert_called_once()


def test_independent_providers():
    first_provider = MultimodalRAGServiceProvider()
    second_provider = MultimodalRAGServiceProvider()

    first_service = object()
    second_service = object()

    with patch(
        FACTORY_PATH,
        side_effect=[first_service, second_service],
    ) as factory:
        assert first_provider.get_service() is first_service
        assert second_provider.get_service() is second_service
        assert factory.call_count == 2


def test_initialization_failure_can_be_retried():
    provider = MultimodalRAGServiceProvider()
    recovered_service = object()

    with patch(
        FACTORY_PATH,
        side_effect=[
            RuntimeError("Initialization failed"),
            recovered_service,
        ],
    ) as factory:
        with pytest.raises(
            RuntimeError,
            match="Initialization failed",
        ):
            provider.get_service()

        assert provider.get_service() is recovered_service
        assert provider.get_service() is recovered_service
        assert factory.call_count == 2
