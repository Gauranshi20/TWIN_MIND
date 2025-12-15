"""
Lightweight metadata storage layer built on SQLite by default.
"""

from datetime import datetime
from typing import List, Optional, Tuple

from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.sql import and_


class MetadataStore:
    def __init__(self, database_url: str = "sqlite:///data/metadata.db") -> None:
        self.engine: Engine = create_engine(database_url, future=True)
        self.meta = MetaData()
        self.table = Table(
            "chunk_metadata",
            self.meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("chunk_id", Integer, nullable=False),
            Column("user_id", String, nullable=True),
            Column("source_type", String, nullable=False),
            Column("source_name", String, nullable=False),
            Column("created_at", DateTime, nullable=False),
            Column("vector_index", Integer, nullable=True),
        )
        self.meta.create_all(self.engine)

    def insert_metadata(
        self,
        chunk_id: int,
        user_id: Optional[str],
        source_type: str,
        source_name: str,
        created_at: Optional[datetime] = None,
        vector_index: Optional[int] = None,
    ) -> None:
        created_at = created_at or datetime.utcnow()
        with self.engine.begin() as conn:
            conn.execute(
                self.table.insert().values(
                    chunk_id=chunk_id,
                    user_id=user_id,
                    source_type=source_type,
                    source_name=source_name,
                    created_at=created_at,
                    vector_index=vector_index,
                )
            )

    def query_by_time_range(
        self,
        start: datetime,
        end: datetime,
        user_id: Optional[str] = None,
    ) -> List[Tuple]:
        conditions = [self.table.c.created_at >= start, self.table.c.created_at <= end]
        if user_id:
            conditions.append(self.table.c.user_id == user_id)
        stmt = select(self.table).where(and_(*conditions))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return rows

