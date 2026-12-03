from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent


def test_mlflow_command_is_one_shell_line():
    svc = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["mlflow"]
    script = svc["command"][-1]
    assert "\n" not in script
    for opt in [
        "--backend-store-uri sqlite:////mlflow/mlflow.db",
        "--artifacts-destination /mlflow/artifacts",
    ]:
        assert opt in script
    hosts = script.split("--allowed-hosts ")[1].strip("'").split(",")
    for host in ["mlflow:5000", "localhost:5000", "localhost:15000", "127.0.0.1:15000"]:
        assert host in hosts


def test_vm_override_keeps_internal_services_on_localhost():
    vm = (ROOT / "docker-compose.vm.yml").read_text()
    for port in ["5000", "4200", "9090"]:
        assert f'"127.0.0.1:{port}:{port}"' in vm
    assert '"8000:8000"' in vm


def test_deploy_keeps_volumes_and_rebuilds_all_services():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci-cd.yml").read_text())
    script = wf["jobs"]["deploy"]["steps"][0]["with"]["script"].strip()
    cmd = "docker compose -f docker-compose.yml -f docker-compose.vm.yml up -d --build"
    assert script.endswith(cmd)
    assert " down" not in script and " -v" not in script and "--volumes" not in script


def test_dvc_remote_has_no_credentials_in_git():
    cfg = (ROOT / ".dvc" / "config").read_text()
    assert "azure://" in cfg
    for key in ("sas_token", "account_key", "connection_string", "sig="):
        assert key not in cfg


def test_pipeline_gets_azure_credentials_from_env():
    env = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["pipeline"]["environment"]
    assert env["AZURE_STORAGE_ACCOUNT"] == "${AZURE_STORAGE_ACCOUNT:-}"
    assert env["AZURE_STORAGE_SAS_TOKEN"] == "${AZURE_STORAGE_SAS_TOKEN:-}"


def test_deploy_discards_local_dvc_changes_before_pull():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci-cd.yml").read_text())
    script = wf["jobs"]["deploy"]["steps"][0]["with"]["script"]
    assert "git checkout -- 'data/*.dvc'" in script
    assert script.index("git checkout -- 'data/*.dvc'") < script.index("git pull")


def test_pipeline_metrics_survive_container_rebuild():
    volumes = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["pipeline"]["volumes"]
    assert "./metrics:/app/metrics" in volumes
