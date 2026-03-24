from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from .config import Settings


class ViolationRepository:
    def __init__(self, settings: Settings) -> None:
        self.enabled = bool(settings.mongodb_uri)
        self._collection: Collection | None = None
        if not self.enabled:
            return

        try:
            client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=4000)
            client.admin.command("ping")
            db = client[settings.mongodb_db]
            self._collection = db[settings.mongodb_collection]
            self._collection.create_index([("timestamp", DESCENDING)])
            self._collection.create_index([("vehicle_id", DESCENDING)])
            self._collection.create_index([("violation_type", DESCENDING)])
        except PyMongoError:
            self.enabled = False
            self._collection = None

    def insert(self, record: Dict[str, Any]) -> None:
        if not self.enabled or self._collection is None:
            return
        payload = dict(record)
        payload["created_at"] = datetime.utcnow()
        try:
            self._collection.insert_one(payload)
        except PyMongoError:
            return

    def recent(self, limit: int = 100, query: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
        if not self.enabled or self._collection is None:
            return []
        try:
            cursor = self._collection.find(query or {}, {"_id": 0}).sort("timestamp", DESCENDING).limit(limit)
            return list(cursor)
        except PyMongoError:
            return []
