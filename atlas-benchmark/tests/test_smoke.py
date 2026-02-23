from pathlib import Path

PROJ_ROOT = Path(__file__).parent.parent


def test_imports():
    import inspect_ai
    import yaml
    import pydantic

    assert True


def test_config_loads():
    import yaml

    config_path = PROJ_ROOT / "configs" / "eval_config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    assert config["evaluation"]["max_steps"] == 15
    assert config["evaluation"]["epochs"] == 3


def test_models_config_loads():
    import yaml

    models_path = PROJ_ROOT / "configs" / "models.yaml"
    with open(models_path) as f:
        config = yaml.safe_load(f)
    assert len(config["models"]) == 6
    model_ids = [m["id"] for m in config["models"]]
    assert "openai/gpt-4o-mini" in model_ids
