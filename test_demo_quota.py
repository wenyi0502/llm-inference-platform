from unittest.mock import Mock

import pytest

import demo_quota


def make_transaction(count=None):
    transaction = Mock()
    document_ref = Mock()
    snapshot = Mock()

    snapshot.exists = count is not None
    snapshot.to_dict.return_value = {
        "count": count
    }

    document_ref.get.return_value = snapshot

    return transaction, document_ref


@pytest.mark.parametrize(
    "count, expected_count",
    [
        (None, 1),
        (0, 1),
        (1, 2),
        (48, 49),
        (49, 50),
    ],
)
def test_reserve_request(count, expected_count):
    transaction, document_ref = make_transaction(count)

    result = demo_quota.reserve_request.to_wrap(
        transaction,
        document_ref,
    )

    assert result is True

    transaction.set.assert_called_once_with(
        document_ref,
        {
            "count": expected_count,
            "updated_at": demo_quota.firestore.SERVER_TIMESTAMP,
        },
        merge=True,
    )


@pytest.mark.parametrize("count", [50, 51, 100])
def test_daily_limit_reached(count):
    transaction, document_ref = make_transaction(count)

    result = demo_quota.reserve_request.to_wrap(
        transaction,
        document_ref,
    )

    assert result is False
    transaction.set.assert_not_called()


@pytest.mark.parametrize(
    "count",
    [-1, "49", 49.5, True],
)
def test_invalid_counter(count):
    transaction, document_ref = make_transaction(count)

    with pytest.raises(ValueError):
        demo_quota.reserve_request.to_wrap(
            transaction,
            document_ref,
        )

    transaction.set.assert_not_called()


def test_firestore_unavailable(monkeypatch):
    client_factory = Mock(
        side_effect=RuntimeError("Connection failed")
    )

    monkeypatch.setattr(
        demo_quota,
        "get_firestore_client",
        client_factory,
    )

    with pytest.raises(
        demo_quota.QuotaUnavailableError,
        match="Daily quota service unavailable",
    ):
        demo_quota.allow_daily_request()


def test_transaction_failure(monkeypatch):
    client = Mock()

    monkeypatch.setattr(
        demo_quota,
        "get_firestore_client",
        lambda: client,
    )

    monkeypatch.setattr(
        demo_quota,
        "reserve_request",
        Mock(side_effect=RuntimeError("Transaction failed")),
    )

    with pytest.raises(
        demo_quota.QuotaUnavailableError
    ):
        demo_quota.allow_daily_request()


@pytest.mark.parametrize(
    "date",
    ["2026-12-06", "2026-12-07"],
)
def test_daily_document_selection(monkeypatch, date):
    client = Mock()
    reserve = Mock(return_value=True)

    monkeypatch.setattr(
        demo_quota,
        "get_firestore_client",
        lambda: client,
    )

    monkeypatch.setattr(
        demo_quota,
        "current_quota_date",
        lambda: date,
    )

    monkeypatch.setattr(
        demo_quota,
        "reserve_request",
        reserve,
    )

    assert demo_quota.allow_daily_request() is True

    client.collection.assert_called_once_with(
        "demo_quotas"
    )

    client.collection.return_value.document.assert_called_once_with(
        date
    )

    client.transaction.assert_called_once_with(
        max_attempts=3
    )

    reserve.assert_called_once_with(
        client.transaction.return_value,
        client.collection.return_value.document.return_value,
    )
