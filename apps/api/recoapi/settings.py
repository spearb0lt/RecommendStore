"""Runtime settings, read from the environment (and .env.local in development)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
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
    # Local MLOps profile only. Empty = no stream: events go to the database and nowhere else.
    reco_kafka_bootstrap: str = ""  # e.g. 127.0.0.1:9092 (the `streaming` Compose profile)
    # Model registry, same profile. Empty = the config files alone decide champion and challenger.
    reco_registry_uri: str = ""  # `local` = the project's MLflow store (artifacts/mlflow.db), or a URI
    reco_rollout_file: str = ""  # a rollout definition file used instead of configs/rollout.yaml
    # real | simulated | all: overrides `traffic` in configs/monitors.yaml for this process (a recorded
    # run on generated visitors reads `simulated`). Empty = what the file says.
    reco_monitor_traffic: str = ""
    # Load every model the profile publishes at start, one after another, and return the freed
    # memory to the system, so the process has its full size before the first request. Unset = on
    # under the live profile (a small host must not load models under concurrent requests), off
    # locally (a developer's API should start at once).
    reco_preload_models: bool | None = None
    # Tracing, same profile. Empty = no tracing. The standard OpenTelemetry variable names.
    otel_exporter_otlp_endpoint: str = ""  # e.g. http://127.0.0.1:4318 (the `observability` profile)
    otel_service_name: str = "recommendstore-api"
    otel_traces_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def live(self) -> bool:
        return self.reco_profile == "live"

    @field_validator("reco_preload_models", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        """`RECO_PRELOAD_MODELS=` with nothing after it, as .env.example ships it, means "not set"."""
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def preload_models(self) -> bool:
        return self.live if self.reco_preload_models is None else self.reco_preload_models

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
