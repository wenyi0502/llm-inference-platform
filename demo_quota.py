import os

from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

from google.cloud import firestore


DAILY_LIMIT = 50
DATABASE_ID = "rag-demo-quota"
COLLECTION_NAME = "demo_quotas"
TIME_ZONE = ZoneInfo("Asia/Taipei")


class QuotaUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_firestore_client():
    return firestore.Client(
        project=os.environ["QUOTA_PROJECT_ID"],
        database=DATABASE_ID,
    )


def current_quota_date():
    return datetime.now(TIME_ZONE).date().isoformat()


@firestore.transactional
def reserve_request(transaction, document_ref):
    snapshot = document_ref.get(
        transaction=transaction,
        timeout=5,
    )

    if snapshot.exists:
        count = snapshot.to_dict()["count"]
    else:
        count = 0

    if type(count) is not int or count < 0:
        raise ValueError("Invalid quota counter")

    if count >= DAILY_LIMIT:
        return False

    transaction.set(
        document_ref,
        {
            "count": count + 1,
            "updated_at": firestore.SERVER_TIMESTAMP,
        },
        merge=True,
    )

    return True


def allow_daily_request():
    try:
        client = get_firestore_client()

        document_ref = client.collection(
            COLLECTION_NAME
        ).document(current_quota_date())

        transaction = client.transaction(
            max_attempts=3
        )

        return reserve_request(
            transaction,
            document_ref,
        )

    except Exception:
        raise QuotaUnavailableError(
            "Daily quota service unavailable"
        ) from None
