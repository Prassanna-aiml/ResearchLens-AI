from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from app.services import arxiv_import_provider
from app.services.arxiv_import_provider import (
    ArxivImportServiceProvider,
)


def test_provider_initially_uninitialized():
    provider = ArxivImportServiceProvider()

    assert provider._service is None


def test_provider_reuses_service(monkeypatch):
    service = Mock()
    factory = Mock(return_value=service)

    monkeypatch.setattr(
        arxiv_import_provider,
        "ArxivImportService",
        factory,
    )

    provider = ArxivImportServiceProvider()

    assert provider.get_service() is service
    assert provider.get_service() is service

    factory.assert_called_once_with()


def test_provider_instances_are_independent(monkeypatch):
    first_service = Mock()
    second_service = Mock()

    factory = Mock(
        side_effect=[
            first_service,
            second_service,
        ],
    )

    monkeypatch.setattr(
        arxiv_import_provider,
        "ArxivImportService",
        factory,
    )

    first = ArxivImportServiceProvider()
    second = ArxivImportServiceProvider()

    assert first.get_service() is first_service
    assert second.get_service() is second_service
    assert factory.call_count == 2


def test_concurrent_initialization(monkeypatch):
    service = Mock()
    factory = Mock(return_value=service)

    monkeypatch.setattr(
        arxiv_import_provider,
        "ArxivImportService",
        factory,
    )

    provider = ArxivImportServiceProvider()

    def get_service(_):
        return provider.get_service()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                get_service,
                range(32),
            ),
        )

    assert all(result is service for result in results)

    factory.assert_called_once_with()


def test_dependency_function(monkeypatch):
    service = Mock()
    provider = Mock()

    provider.get_service.return_value = service

    monkeypatch.setattr(
        arxiv_import_provider,
        "arxiv_import_service_provider",
        provider,
    )

    assert arxiv_import_provider.get_arxiv_import_service() is service

    provider.get_service.assert_called_once_with()
