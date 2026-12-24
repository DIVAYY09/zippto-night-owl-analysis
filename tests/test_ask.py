"""Security, gate, preset reconciliation, and mocked-Groq tests for Bonus Item 3 (Ask)."""

from __future__ import annotations

from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import duckdb
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
import httpx
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.ask as ask_mod
from src.ask import (
    ASK_MAX_ROWS,
    ASK_PRESETS,
    ASK_THREADS,
    SQLValidationError,
    answer_natural_language_question,
    build_ask_messages,
    create_locked_ask_connection,
    execute_readonly_sql,
    run_preset_question,
    validate_select_sql,
)

APP_PATH = REPO_ROOT / "app" / "app.py"
ANSWERS_MD = REPO_ROOT / "reports" / "answers.md"


@pytest.fixture(scope="module")
def locked_con() -> duckdb.DuckDBPyConnection:
    con = create_locked_ask_connection()
    yield con
    con.close()


def _parse_answers_md(path: Path = ANSWERS_MD) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*\*\*(Q\d+)\*\*:[^|]*\|\s*([^|]+?)\s*\|", line)
        if m:
            parsed[m.group(1)] = m.group(2).strip()
    assert len(parsed) == 12
    return parsed


class _FakeGroqClient:
    """Minimal mock of the official Groq client (models.list + chat.completions.create)."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply_content: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.models_list = models if models is not None else ["openai/gpt-oss-120b"]
        self.reply_content = reply_content
        self.error = error
        self.captured_kwargs: dict[str, object] | None = None

        outer = self

        class _Models:
            def list(self):
                return SimpleNamespace(
                    data=[SimpleNamespace(id=m) for m in outer.models_list]
                )

        class _Completions:
            def create(self, **kwargs):
                outer.captured_kwargs = kwargs
                if outer.error is not None:
                    raise outer.error
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=outer.reply_content)
                        )
                    ]
                )

        self.models = _Models()
        self.chat = SimpleNamespace(completions=_Completions())


def _fake_http_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


# ---------------------------------------------------------------------------
# 1. Locked DuckDB settings, destructive SQL, multi-statement, file reading
# ---------------------------------------------------------------------------

def test_locked_connection_settings_and_resource_limits(
    locked_con: duckdb.DuckDBPyConnection,
) -> None:
    ext = locked_con.execute("SELECT current_setting('enable_external_access')").fetchone()[0]
    locked = locked_con.execute("SELECT current_setting('lock_configuration')").fetchone()[0]
    threads = locked_con.execute("SELECT current_setting('threads')").fetchone()[0]
    mem = str(locked_con.execute("SELECT current_setting('memory_limit')").fetchone()[0])

    assert ext is False
    assert locked is True
    assert int(threads) == ASK_THREADS
    assert mem != ""


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders WHERE week = 1",
        "INSERT INTO assigned_users VALUES ('X', 'control', 1)",
        "UPDATE orders SET gmv = 0",
        "CREATE TABLE evil AS SELECT 1 AS a",
        "ALTER TABLE orders DROP COLUMN city",
        "COPY orders TO 'evil.csv'",
        "ATTACH 'evil.db' AS evil",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "PRAGMA database_size",
        "SELECT 1; DROP TABLE orders",
        "SELECT 1; SELECT 2",
    ],
)
def test_destructive_and_multi_statement_sql_rejected(
    locked_con: duckdb.DuckDBPyConnection,
    bad_sql: str,
) -> None:
    before_orders = locked_con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    before_users = locked_con.execute("SELECT SUM(assigned_users) FROM assigned_users").fetchone()[0]

    with pytest.raises(SQLValidationError):
        validate_select_sql(bad_sql, con=locked_con)
    with pytest.raises(SQLValidationError):
        execute_readonly_sql(locked_con, bad_sql)

    after_orders = locked_con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    after_users = locked_con.execute("SELECT SUM(assigned_users) FROM assigned_users").fetchone()[0]
    assert after_orders == before_orders
    assert after_users == before_users


def test_file_reading_blocked_even_when_gate_bypassed_using_temp_decoy(
    locked_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    """Use a temporary decoy file — NEVER the real .streamlit/secrets.toml."""
    decoy_token = "DECOY_SENTINEL_VALUE_99999"
    decoy_toml = tmp_path / "decoy_secrets.toml"
    decoy_toml.write_text(f'FAKE_KEY = "{decoy_token}"\n', encoding="utf-8")
    decoy_csv = tmp_path / "decoy.csv"
    decoy_csv.write_text("col\nhello\n", encoding="utf-8")

    p_toml = str(decoy_toml.resolve()).replace("\\", "/")
    p_csv = str(decoy_csv.resolve()).replace("\\", "/")
    p_parquet = str((REPO_ROOT / "app" / "data" / "orders_fact.parquet").resolve()).replace("\\", "/")

    for bypass_sql in [
        f"SELECT * FROM read_text('{p_toml}')",
        f"SELECT * FROM read_csv('{p_csv}')",
        f"SELECT * FROM read_parquet('{p_parquet}')",
        "SELECT * FROM glob('*')",
    ]:
        with pytest.raises(duckdb.PermissionException) as exc_info:
            locked_con.execute(bypass_sql).fetchall()
        assert decoy_token not in str(exc_info.value)

    # Attempting to unlock configuration must also fail directly on the connection
    with pytest.raises(duckdb.InvalidInputException):
        locked_con.execute("SET enable_external_access = true;")


def test_row_cap_truncation_and_zero_rows(
    locked_con: duckdb.DuckDBPyConnection,
) -> None:
    res = execute_readonly_sql(locked_con, "SELECT order_id FROM orders LIMIT 1000")
    assert res["row_count"] == ASK_MAX_ROWS == 200
    assert len(res["df"]) == 200
    assert res["truncated"] is True

    empty_res = execute_readonly_sql(
        locked_con, "SELECT order_id FROM orders WHERE city = 'NoSuchCity'"
    )
    assert empty_res["row_count"] == 0
    assert empty_res["truncated"] is False
    assert empty_res["df"].empty


# ---------------------------------------------------------------------------
# 2. Six presets run offline & presets 1, 3, 4, 5 reconcile against answers.md
# ---------------------------------------------------------------------------

def test_all_six_presets_and_answers_md_reconciliation(
    locked_con: duckdb.DuckDBPyConnection,
) -> None:
    assert len(ASK_PRESETS) == 6
    answers = _parse_answers_md()

    outputs = {}
    for preset in ASK_PRESETS:
        out = run_preset_question(locked_con, preset["id"])
        assert out["status"] == "ok"
        assert out["row_count"] > 0
        outputs[preset["id"]] = out["df"]

    # Preset 1 == Q2
    df_q2 = outputs["q2_net_gmv_by_city"]
    q2_built = "; ".join(
        f"{int(r['city_rank'])}. {r['city']}: Rs {float(r['net_gmv']):,.2f}"
        for _, r in df_q2.iterrows()
    )
    assert q2_built == answers["Q2"]

    # Preset 3 == Q7
    df_q7 = outputs["q7_night_contrib_by_city"]
    top = df_q7.iloc[0]
    assert answers["Q7"].startswith(
        f"{top['city']} at Rs {float(top['contribution_per_night_order']):,.2f} per night order"
    )
    for _, r in df_q7.iterrows():
        assert (
            f"{r['city']} (Rs {float(r['contribution_per_night_order']):,.2f})"
            in answers["Q7"]
        )

    # Preset 4 == Q12
    r12 = outputs["q12_experiment_lift"].iloc[0]
    q12_built = (
        f"Free delivery: {float(r12['free_night_orders_per_user']):.4f} night orders/user; "
        f"Control: {float(r12['control_night_orders_per_user']):.4f} night orders/user; "
        f"Lift: {float(r12['lift_pct']):+.2f}%"
    )
    assert q12_built == answers["Q12"]

    # Preset 5 == Q5
    df_q5 = outputs["q5_ontime_night_vs_day"]
    q5_built = "; ".join(
        f"{r['period']}: {float(r['on_time_pct']):.2f}%"
        for _, r in df_q5.iterrows()
    )
    assert q5_built == answers["Q5"]


# ---------------------------------------------------------------------------
# 3. Mocked Groq: prompt hygiene, happy path, refusal, error mapping
# ---------------------------------------------------------------------------

def test_prompt_contains_only_schema_definitions_and_question() -> None:
    q = "What is the average order value by city since launch?"
    msgs = build_ask_messages(q)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": q}
    sys_text = msgs[0]["content"]
    assert "TABLE 1: orders" in sys_text
    assert "TABLE 2: assigned_users" in sys_text
    assert "BUSINESS DEFINITIONS" in sys_text
    # Ensure no raw order/customer identifiers or real secrets appear
    assert "C000000" not in sys_text
    assert "gsk_" not in sys_text


def test_mocked_groq_happy_path_and_unanswerable(
    locked_con: duckdb.DuckDBPyConnection,
) -> None:
    fake_ok = _FakeGroqClient(
        reply_content=json.dumps(
            {
                "answerable": True,
                "sql": "SELECT COUNT(*) AS delivered_orders FROM orders",
                "explanation": "Counts all cleaned delivered orders across Weeks 1-16.",
            }
        )
    )
    out = answer_natural_language_question(
        locked_con,
        "How many delivered orders are there?",
        api_key="test-fake-key",
        model="openai/gpt-oss-120b",
        client=fake_ok,
    )
    assert out["status"] == "ok"
    assert int(out["df"].iloc[0, 0]) == 316981
    assert fake_ok.captured_kwargs is not None
    assert fake_ok.captured_kwargs["model"] == "openai/gpt-oss-120b"
    assert fake_ok.captured_kwargs["response_format"] == {"type": "json_object"}

    fake_refuse = _FakeGroqClient(
        reply_content=json.dumps(
            {
                "answerable": False,
                "reason": "Weather data is not available in these tables.",
            }
        )
    )
    refused = answer_natural_language_question(
        locked_con,
        "Did rain increase night orders in Mumbai?",
        api_key="test-fake-key",
        model="openai/gpt-oss-120b",
        client=fake_refuse,
    )
    assert refused["status"] == "unanswerable"
    assert "Weather" in refused["message"]


def test_mocked_groq_errors_and_missing_key(
    locked_con: duckdb.DuckDBPyConnection,
) -> None:
    fake_secret = "FAKE_SECRET_DO_NOT_ECHO"

    # Missing key
    no_key = answer_natural_language_question(
        locked_con, "Total orders?", api_key=None, model="openai/gpt-oss-120b"
    )
    assert no_key["status"] == "error"
    assert no_key["error_kind"] == "missing_config"
    assert "preset" in no_key["message"].lower()

    # Model absent from models.list()
    missing_model_client = _FakeGroqClient(models=["some-other-model"])
    bad_m = answer_natural_language_question(
        locked_con,
        "Total orders?",
        api_key=fake_secret,
        model="retired-model-name",
        client=missing_model_client,
    )
    assert bad_m["status"] == "error"
    assert bad_m["error_kind"] == "model_not_found"
    assert fake_secret not in bad_m["message"]

    # SDK exceptions + malformed JSON
    cases = [
        (
            AuthenticationError("bad key", response=_fake_http_response(401), body=None),
            "auth_error",
        ),
        (
            RateLimitError("429", response=_fake_http_response(429), body=None),
            "rate_limit",
        ),
        (
            NotFoundError("404", response=_fake_http_response(404), body=None),
            "model_not_found",
        ),
        (
            APIConnectionError(request=httpx.Request("POST", "https://api.groq.com")),
            "network_error",
        ),
        (
            APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")),
            "network_error",
        ),
    ]
    for exc, expected_kind in cases:
        client = _FakeGroqClient(error=exc)
        res = answer_natural_language_question(
            locked_con,
            "Total orders?",
            api_key=fake_secret,
            model="openai/gpt-oss-120b",
            client=client,
        )
        assert res["status"] == "error"
        assert res["error_kind"] == expected_kind
        assert fake_secret not in res["message"]

    # Malformed JSON reply
    bad_json_client = _FakeGroqClient(reply_content="not valid json at all")
    res_bad = answer_natural_language_question(
        locked_con,
        "Total orders?",
        api_key=fake_secret,
        model="openai/gpt-oss-120b",
        client=bad_json_client,
    )
    assert res_bad["status"] == "error"
    assert res_bad["error_kind"] == "bad_json"
    assert fake_secret not in res_bad["message"]


# ---------------------------------------------------------------------------
# 4. AppTest with no API key (presets still work) & gitignore check on secrets
# ---------------------------------------------------------------------------

def test_apptest_ask_without_key_shows_message_and_presets_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ask_mod, "get_groq_config", lambda secrets=None: (None, None))
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.button(key="nav_ask").click().run()
    assert not at.exception
    md = unescape("\n".join(m.value for m in at.markdown))
    assert "GROQ_API_KEY" in md
    assert "preset questions below still work" in md

    # Click a preset button offline without API key
    at.button(key="btn_ask_preset_q2_net_gmv_by_city").click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 4
    assert any("SUM(net_gmv)" in c.value for c in at.code)


def test_secrets_file_is_gitignored() -> None:
    proc = subprocess.run(
        ["git", "check-ignore", ".streamlit/secrets.toml"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert ".streamlit/secrets.toml" in proc.stdout
