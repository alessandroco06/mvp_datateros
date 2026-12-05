"""Force tests to run against an isolated local SQLite DB (never Supabase)."""
import os
from pathlib import Path

_TEST_DB = Path(__file__).resolve().parent.parent / "cred_test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"
