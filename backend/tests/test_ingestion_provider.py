from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from app.services import ingestion_provider
from app.services.ingestion_provider import (
    DocumentIngestionServiceProvider,
)


def test_provider_initially_uninitialized():
    provider = DocumentIngestionServiceProvider()

    assert provider._service is None


def test_provider_reuses_service(monkeypatch):
    service = Mock()
    factory = Mock(return_value=service)

    monkeypatch.setattr(
        ingestion_provider,
        "DocumentIngestionService",
        factory,
    )

    provider = DocumentIngestionServiceProvider()

    first = provider.get_service()
    second = provider.get_service()

    assert first is service
    assert second is service

    factory.assert_called_once_with()


def test_provider_instances_are_independent(monkeypatch):
    first_service = Mock()
    second_service = Mock()

    factory = Mock(
        side_effect=[
            first_service,
            second_service,
        ]
    )

    monkeypatch.setattr(
        ingestion_provider,
        "DocumentIngestionService",
        factory,
    )

    first = DocumentIngestionServiceProvider()
    second = DocumentIngestionServiceProvider()

    assert first.get_service() is first_service
    assert second.get_service() is second_service
    assert factory.call_count == 2


def test_concurrent_provider_initialization(monkeypatch):
    service = Mock()
    factory = Mock(return_value=service)

    monkeypatch.setattr(
        ingestion_provider,
        "DocumentIngestionService",
        factory,
    )

    provider = DocumentIngestionServiceProvider()

    def get_service(_):
        return provider.get_service()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                get_service,
                range(32),
            )
        )

    assert all(result is service for result in results)

    factory.assert_called_once_with()


def test_dependency_function(monkeypatch):
    service = Mock()
    provider = Mock()

    provider.get_service.return_value = service

    monkeypatch.setattr(
        ingestion_provider,
        "document_ingestion_service_provider",
        provider,
    )

    assert ingestion_provider.get_document_ingestion_service() is service

    provider.get_service.assert_called_once_with()
