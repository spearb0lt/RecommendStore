"""The keys-file parser: tolerant of junk, never noisy."""

from __future__ import annotations

from reco import config


def test_env_file_parser_reads_assignments_and_ignores_everything_else(tmp_path, capsys, caplog):
    f = tmp_path / "keys.env"
    f.write_text(
        "# comment\n"
        "A_API_KEY=abc123\n"
        "export B_API_KEY = 'quoted value'\n"
        'C_API_KEY="x#y"\n'
        "D_API_KEY=value # trailing note\n"
        "EMPTY_API_KEY=\n"
        "\n"
        "fetch('https://example.com', {\n"
        "  headers: { 'Authorization': 'Bearer not-a-real-key' },\n"
        "})\n",
        encoding="utf-8",
    )
    out = config._parse_env_file(f)
    assert out == {
        "A_API_KEY": "abc123",
        "B_API_KEY": "quoted value",
        "C_API_KEY": "x#y",
        "D_API_KEY": "value",
    }
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert not caplog.records


def test_secrets_prefers_environment_and_drops_empty(tmp_path, monkeypatch):
    f = tmp_path / "keys.env"
    f.write_text("GROQ_API_KEY=from-file\nOPENAI_API_KEY=\n", encoding="utf-8")
    monkeypatch.setenv("RECO_SECRETS_FILE", str(f))
    monkeypatch.setenv("MISTRAL_API_KEY", "from-env")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config.secrets.cache_clear()
    try:
        s = config.secrets()
        assert s["GROQ_API_KEY"] == "from-file"
        assert s["MISTRAL_API_KEY"] == "from-env"
        assert "OPENAI_API_KEY" not in s
        assert config.secret("OPENAI_API_KEY") is None
    finally:
        config.secrets.cache_clear()
