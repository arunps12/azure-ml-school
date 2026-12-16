import sqlite3
import uuid
from abc import ABC, abstractmethod
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class Backend(ABC):
    """Abstract interface for production data storage."""

    @abstractmethod
    def save(
        self,
        model_input: pd.DataFrame,
        model_output: list[dict[str, Any]],
    ) -> None:
        """Save prediction inputs and outputs."""
        ...

    @abstractmethod
    def load(
        self,
        limit: int = 100,
    ) -> pd.DataFrame:
        """Load previously collected production data."""
        ...


class Local(Backend):
    """Local SQLite backend for prediction data collection."""

    def __init__(
        self,
        database: str | Path = "data/penguins.db",
    ) -> None:
        self.database = Path(database)

    def save(
        self,
        model_input: pd.DataFrame,
        model_output: list[dict[str, Any]],
    ) -> None:
        """Store prediction inputs and outputs in SQLite."""

        if len(model_input) != len(model_output):
            raise ValueError("Input and output lengths must match.")

        if model_input.empty:
            return

        self.database.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = model_input.copy()

        data["uuid"] = [str(uuid.uuid4()) for _ in range(len(data))]

        data["date"] = datetime.now(UTC).isoformat()

        data["prediction"] = [item["prediction"] for item in model_output]

        data["confidence"] = [item["confidence"] for item in model_output]

        # Actual labels will be supplied during monitoring.
        data["target"] = None

        with closing(sqlite3.connect(self.database)) as connection:
            data.to_sql(
                name="data",
                con=connection,
                if_exists="append",
                index=False,
            )

    def load(
        self,
        limit: int = 100,
    ) -> pd.DataFrame:
        """Load the most recent collected observations."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        if not self.database.exists():
            return pd.DataFrame()

        with closing(sqlite3.connect(self.database)) as connection:
            table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'data'"
            ).fetchone()

            if table is None:
                return pd.DataFrame()

            return pd.read_sql_query(
                "SELECT * FROM data ORDER BY date DESC, rowid DESC LIMIT ?",
                connection,
                params=(limit,),
            )
