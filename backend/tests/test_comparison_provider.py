from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from app.services.comparison_provider import (
    ComparisonServiceProvider,
    get_comparison_service,
)

SERVICE_PATH = "app.services.comparison_provider.ComparisonService"


def test_provider_is_lazy():
    with patch(SERVICE_PATH) as factory:
        ComparisonServiceProvider()

        factory.assert_not_called()


def test_provider_creates_service():
    with patch(SERVICE_PATH) as factory:
        provider = ComparisonServiceProvider()

        assert provider.get() is factory.return_value

        factory.assert_called_once_with()


def test_provider_reuses_service():
    with patch(SERVICE_PATH) as factory:
        provider = ComparisonServiceProvider()

        first = provider.get()
        second = provider.get()

        assert first is second

        factory.assert_called_once_with()


def test_provider_thread_safety():
    with patch(SERVICE_PATH) as factory:
        provider = ComparisonServiceProvider()

        with ThreadPoolExecutor(max_workers=8) as executor:
            services = list(
                executor.map(
                    lambda _: provider.get(),
                    range(100),
                )
            )

        assert all(service is services[0] for service in services)

        factory.assert_called_once_with()


def test_provider_recovers_after_initialization_failure():
    with patch(SERVICE_PATH) as factory:
        instance = object()

        factory.side_effect = [
            RuntimeError("Initialization failed"),
            instance,
        ]

        provider = ComparisonServiceProvider()

        with pytest.raises(
            RuntimeError,
            match="Initialization failed",
        ):
            provider.get()

        assert provider.get() is instance
        assert provider.get() is instance
        assert factory.call_count == 2


def test_dependency_function():
    with patch(
        "app.services.comparison_provider.comparison_service_provider"
    ) as provider:
        assert get_comparison_service() is provider.get.return_value

        provider.get.assert_called_once_with()
