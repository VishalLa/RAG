#!/usr/bin/env python3
from __future__ import annotations

from typing import Optional, Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session as SASession
from sqlalchemy.orm import sessionmaker

from . import tables
from ..config import Config


class DatabaseManager:
    def __init__(
        self,
        config: Optional[Config] = None,
        echo: bool = False
    ) -> None:
        self.config = config if config is not None else Config.from_env()
        connect_args = {"check_same_thread": False} if self.config.DB_URL.startswith("sqlite") else {}
        self.engine: Engine = create_engine(
            self.config.DB_URL,
            echo=echo,
            connect_args=connect_args,
        )
        self._session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False
        )
        
    
    def init_db(self) -> None:
        inspector = inspect(self.engine)
        if inspector.has_table("sessions"):
            columns = {column["name"] for column in inspector.get_columns("sessions")}
            if "id" not in columns:
                pass
        tables.Base.metadata.create_all(self.engine)
            
            
    @contextmanager
    def session_scope(self) -> Iterator[SASession]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    
    
    @property
    def new_session(self) -> SASession:
        return self._session_factory()
    
    
    def healthcheck(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELEECT 1"))
            return True
        except Exception:
            return False
        

_default_session: Optional[SASession] = None

def get_session_factory(config: Optional[Config] = None) -> SASession:
    global _default_session
    if _default_session is None:
        _default_session = DatabaseManager(config=config).new_session
    return _default_session

