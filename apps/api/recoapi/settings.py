"""Runtime settings, read from the environment (and .env.local in development)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from reco import config

INSECURE_SECRETS = {"", "change-me"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(config.ROOT / ".env.local"), extra="ignore")

    database_url: str = "postgresql+psycopg://reco:reco@localhost:5433/reco"
    session_secret: str = "change-me"
    reco_profile: Literal["local", "live"] = "local"
    llm_mode: Literal["off", "light", "full"] = "off"
    llm_provider: str = ""
    cors_origins: str = "http://localhost:3000"
    cookie_name: str = "rs_session"
    cookie_max_age_days: int = 180
    free_shipping_cents: int = 3500
    shipping_standard_cents: int = 499
    shipping_express_cents: int = 1499
    internal_token: str = ""  # requests carrying this in X-Reco-Internal are flagged is_internal
    store_candidates: bool = True  # store the candidate pool with every impression (sampled on live)
    candidate_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    rate_limit_per_minute: int = 600
    auth_rate_limit_per_minute: int = 12
    assistant_rate_limit_per_minute: int = 10  # assistant turns per visitor: each one costs model calls
    llm_test_rate_limit_per_minute: int = 3  # provider health checks per visitor

    @property
    def live(self) -> bool:
        return self.reco_profile == "live"

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def check(self) -> None:
        if self.live and self.session_secret in INSECURE_SECRETS:
            raise RuntimeError("SESSION_SECRET must be set to a random value on the live profile")
        if len(self.session_secret) < 8 and self.session_secret not in INSECURE_SECRETS:
            raise RuntimeError("SESSION_SECRET is too short")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.check()
    return s
