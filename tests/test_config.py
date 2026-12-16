from pathlib import Path
import pytest

from iotabot.config import (
    load_config,
    load_config_from_dict,
    parse_duration,
    split_model_ref,
)
from iotabot.errors import ConfigError


def _example_env() -> dict[str, str]:
    return {
        "MODEL_API_KEY": "sk-primary",
        "GATEWAY_BASE_URL": "https://gateway.example.com/v1",
        "GATEWAY_API_KEY": "sk-gateway",
        "GITHUB_MCP_URL": "https://mcp.example.com/github",
        "GITHUB_TOKEN": "ghp-test",
        "GITHUB_OWNER": "acme",
        "GITHUB_REPO": "iotabot",
        "PROJECT_API_KEY": "key-proj",
        "MOBILE_API_KEY": "key-mob",
        "TG_DEV_GROUP_ID": "-1001234567890",
        "TG_GITHUB_THREAD_ID": "42",
        "READONLY_API_KEY": "key-ro",
        "ACP_KEY": "key-acp",
        "TELEGRAM_TOKEN": "123456:ABC",
        "TG_ADMIN_ID": "999001",
        "COMMUNITY_TG_TOKEN": "654321:XYZ",
    }


def test_load_example_config():
    cfg = load_config(Path(__file__).parent.parent / "config.example.yml", env=_example_env())
    assert cfg.server.port == 8080
    assert cfg.agent.model == "primary/gpt-4.1"
    assert cfg.agent.fast_model == "gateway/openai/gpt-4.1-mini"
    assert cfg.resolve_models("readonly_api") == (
        "gateway/openai/gpt-4.1-mini",
        "gateway/openai/gpt-4.1-mini",
    )
    # Provider/model split only at first slash
    pname, _, mname, limits = cfg.resolve_provider_and_model("gateway/openai/gpt-4.1-mini")
    assert pname == "gateway"
    assert mname == "openai/gpt-4.1-mini"
    assert limits is not None and limits.context_window == 32000

    # Full env var metadata tracked for defaults
    meta = cfg.get_default_meta("channels.project_api.tools.telegram.send_message.defaults.chat_id")
    assert meta.full_env_ref is True
    assert meta.env_var_name == "TG_DEV_GROUP_ID"


def test_duration_and_model_ref():
    assert parse_duration("30s") == 30.0
    assert parse_duration("5m") == 300.0
    assert parse_duration("2h") == 7200.0
    assert parse_duration("7d") == 7 * 86400.0
    assert parse_duration("0") == 0.0
    assert split_model_ref("gateway/vendor/model-x") == ("gateway", "vendor/model-x")
    with pytest.raises(ConfigError):
        split_model_ref("no_slash")


def test_missing_env_reports_field_and_var():
    raw = {
        "providers": {"p": {"base_url": "http://x", "api_key": "${MISSING_SECRET}"}},
        "agent": {"model": "p/m"},
    }
    with pytest.raises(ConfigError, match="MISSING_SECRET"):
        load_config_from_dict(raw, env={})


def test_fast_model_fallback_and_channel_override():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "channels": {
            "c1": {"type": "api", "api_keys": ["k1"], "model": "p/custom"},
        },
    }
    cfg = load_config_from_dict(raw, env={})
    # Without global fast_model, c1 reuses its own effective main model
    assert cfg.resolve_models("c1") == ("p/custom", "p/custom")

    raw["agent"]["fast_model"] = "p/fast"
    cfg2 = load_config_from_dict(raw, env={})
    # Overriding only channel main model keeps global fast_model
    assert cfg2.resolve_models("c1") == ("p/custom", "p/fast")


def test_reject_forbidden_plugin_fields_and_collisions():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m"},
        "plugins": {"bad": {"model": "p/m"}},
    }
    with pytest.raises(ConfigError, match="cannot define agent/channel fields"):
        load_config_from_dict(raw, env={})

    raw2 = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m"},
        "mcp": {"servers": {"dup": {"transport": "http", "url": "http://mcp"}}},
        "channels": {"dup": {"type": "api", "api_keys": ["k1"]}},
    }
    with pytest.raises(ConfigError, match="collision"):
        load_config_from_dict(raw2, env={})


def test_duplicate_and_empty_api_keys():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m"},
        "channels": {
            "a": {"type": "api", "api_keys": ["same"]},
            "b": {"type": "api", "api_keys": ["same"]},
        },
    }
    with pytest.raises(ConfigError, match="Duplicate api_key"):
        load_config_from_dict(raw, env={})

    # Same key across different protocols is allowed because protocols are separate
    raw["channels"]["b"]["type"] = "acp"
    cfg = load_config_from_dict(raw, env={})
    assert cfg.channels["b"].type == "acp"


def test_prompt_file_and_compaction_ratios(tmp_path: Path):
    prompt_file = tmp_path / "sys.md"
    prompt_file.write_text("Custom prompt body.", encoding="utf-8")
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {
            "model": "p/m",
            "system_prompt": "file://sys.md",
            "system_prompt_append": "Extra line.",
        },
        "context": {"compact_threshold": 0.5, "compact_target": 0.6},
    }
    with pytest.raises(ConfigError, match="compact_target"):
        load_config_from_dict(raw, base_dir=tmp_path, env={})

    raw["context"] = {"compact_threshold": 0.8, "compact_target": 0.5}
    cfg = load_config_from_dict(raw, base_dir=tmp_path, env={})
    assert cfg.resolve_system_prompt() == "Custom prompt body.\n\nExtra line."


def test_default_config_path_xdg():
    from iotabot.config import default_config_path, default_storage_path

    p_xdg = default_config_path(env={"XDG_CONFIG_HOME": "/tmp/custom-xdg"})
    assert p_xdg == Path("/tmp/custom-xdg/iotabot/config.yml")

    p_default = default_config_path(env={})
    assert p_default == Path.home() / ".config" / "iotabot" / "config.yml"

    db_xdg = default_storage_path(env={"XDG_DATA_HOME": "/tmp/custom-data"})
    assert db_xdg == Path("/tmp/custom-data/iotabot/data.db")

    db_default = default_storage_path(env={})
    assert db_default == Path.home() / ".local" / "share" / "iotabot" / "data.db"

    # Omitting storage section uses XDG default path
    cfg = load_config_from_dict(
        {"providers": {"p": {"base_url": "http://x"}}, "agent": {"model": "p/m"}},
        env={"XDG_DATA_HOME": "/tmp/custom-data"},
    )
    assert cfg.storage.path == "/tmp/custom-data/iotabot/data.db"

