"""
Simple natural language time parser for relative ranges.
"""

from datetime import date, datetime, timedelta
from typing import Tuple


class TimeParser:
    def parse(self, text: str) -> Tuple[datetime, datetime]:
        text = text.lower().strip()
        today = date.today()
        if text == "today":
            start = datetime.combine(today, datetime.min.time())
            end = datetime.combine(today, datetime.max.time())
        elif text == "yesterday":
            day = today - timedelta(days=1)
            start = datetime.combine(day, datetime.min.time())
            end = datetime.combine(day, datetime.max.time())
        elif text == "last week":
            end = datetime.combine(today, datetime.max.time())
            start = end - timedelta(days=7)
        elif text == "last month":
            end = datetime.combine(today, datetime.max.time())
            start = end - timedelta(days=30)
        elif self._is_iso_date(text):
            day = datetime.fromisoformat(text)
            start = datetime.combine(day.date(), datetime.min.time())
            end = datetime.combine(day.date(), datetime.max.time())
        else:
            raise ValueError("Unsupported temporal intent")
        return start, end

    def _is_iso_date(self, text: str) -> bool:
        try:
            datetime.fromisoformat(text)
            return True
        except ValueError:
            return False

