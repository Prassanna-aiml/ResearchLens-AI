from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from app.services.visual_indexing_provider import (
    VisualIndexingServiceProvider,
    get_visual_indexing_service,
    visual_indexing_service_provider,
)

MODULE = "app.services.visual_indexing_provider"


def test_provider_is_lazy():
    with patch(
        f"{MODULE}.VisualIndexingService"
    ) as constructor:
        provider = VisualIndexingServiceProvider()

        assert provider._service is None

        constructor.assert_not_called()


def test_first_access_initializes_service():
    with patch(
        f"{MODULE}.VisualIndexingService"
    ) as constructor:
        provider = VisualIndexingServiceProvider()

        service = provider.get_service()

        constructor.assert_called_once_with()

        assert service is constructor.return_value


def test_repeated_access_reuses_service():
    provider = VisualIndexingServiceProvider()

    first = provider.get_service()
    second = provider.get_service()

    assert first is second


def test_concurrent_access_initializes_once():
    with patch(
        f"{MODULE}.VisualIndexingService"
    ) as constructor:
        provider = VisualIndexingServiceProvider()

        with ThreadPoolExecutor(
            max_workers=8
        ) as executor:
            services = list(
                executor.map(
                    lambda _: provider.get_service(),
                    range(32),
                )
            )

        constructor.assert_called_once_with()

        assert all(
            service is services[0]
            for service in services
        )


def test_independent_providers():
    first = VisualIndexingServiceProvider()
    second = VisualIndexingServiceProvider()

    assert (
        first.get_service()
        is not second.get_service()
    )


def test_initialization_failure_can_retry():
    with patch(
        f"{MODULE}.VisualIndexingService"
    ) as constructor:
        expected = object()

        constructor.side_effect = [
            RuntimeError("Initialization failed"),
            expected,
        ]

        provider = VisualIndexingServiceProvider()

        with pytest.raises(RuntimeError):
            provider.get_service()

        assert provider._service is None

        assert provider.get_service() is expected

        assert constructor.call_count == 2


def test_global_dependency_uses_provider():
    with patch.object(
        visual_indexing_service_provider,
        "get_service",
    ) as get_service:
        result = get_visual_indexing_service()

        get_service.assert_called_once_with()

        assert result is get_service.return_value
