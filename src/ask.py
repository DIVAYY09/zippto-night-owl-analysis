"""Read-only natural-language SQL ("Ask the data") backed by Groq and locked DuckDB."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from typing import Any, Mapping

import duckdb
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    NotFoundError,
    RateLimitError,
)
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DATA_DIR = REPO_ROOT / "app" / "data"
ORDERS_FACT_PATH = APP_DATA_DIR / "orders_fact.parquet"
ASSIGNED_COUNTS_PATH = APP_DATA_DIR / "experiment_assigned_counts.parquet"

EXPECTED_GROQ_MODEL = "openai/gpt-oss-120b"
ASK_MEMORY_LIMIT = "512MB"
ASK_THREADS = 2
ASK_MAX_ROWS = 200
ASK_TIMEOUT_SECONDS = 10.0
ASK_MAX_QUESTION_CHARS = 300
ASK_MAX_SESSION_CALLS = 20


class SQLValidationError(ValueError):
    """Raised when SQL fails the single-SELECT parser gate."""


class SQLBlockedError(PermissionError):
    """Raised when DuckDB's locked configuration blocks an operation."""


class SQLTimeoutError(TimeoutError):
    """Raised when a query exceeds the execution time limit."""


class SQLExecutionError(RuntimeError):
    """Raised when a valid SELECT fails during DuckDB execution."""


ASK_PRESETS: list[dict[str, str]] = [
    {
        "id": "q2_net_gmv_by_city",
        "label": "Delivered orders & net GMV by city",
        "description": "Delivered orders and net GMV (GMV minus refunds) by city since launch (matches Q2).",
        "sql": (
            "SELECT\n"
            "    ROW_NUMBER() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,\n"
            "    city,\n"
            "    COUNT(*) AS delivered_orders,\n"
            "    ROUND(SUM(net_gmv), 2) AS net_gmv\n"
            "FROM orders\n"
            "WHERE since_launch\n"
            "GROUP BY city\n"
            "ORDER BY net_gmv DESC"
        ),
    },
    {
        "id": "night_share_by_week",
        "label": "Night share by week",
        "description": "Night orders as a percentage of all delivered orders by week since launch (Weeks 9-16).",
        "sql": (
            "SELECT\n"
            "    week,\n"
            "    COUNT(*) FILTER (WHERE is_night) AS night_orders,\n"
            "    COUNT(*) AS total_orders,\n"
            "    ROUND(100.0 * COUNT(*) FILTER (WHERE is_night) / COUNT(*), 2) AS night_share_pct\n"
            "FROM orders\n"
            "WHERE since_launch\n"
            "GROUP BY week\n"
            "ORDER BY week"
        ),
    },
    {
        "id": "q7_night_contrib_by_city",
        "label": "Night contribution by city",
        "description": "Contribution margin per delivered night order by city since launch, lowest first (matches Q7).",
        "sql": (
            "SELECT\n"
            "    city,\n"
            "    COUNT(*) AS night_orders,\n"
            "    ROUND(SUM(contribution) / COUNT(*), 2) AS contribution_per_night_order\n"
            "FROM orders\n"
            "WHERE since_launch AND is_night\n"
            "GROUP BY city\n"
            "ORDER BY contribution_per_night_order ASC"
        ),
    },
    {
        "id": "q12_experiment_lift",
        "label": "Free vs control night orders/user",
        "description": "Intention-to-treat night orders per assigned user across all 42,000 users and % lift (matches Q12).",
        "sql": (
            "WITH group_users AS (\n"
            "    SELECT experiment_group, SUM(assigned_users) AS assigned_users\n"
            "    FROM assigned_users\n"
            "    GROUP BY experiment_group\n"
            "),\n"
            "group_orders AS (\n"
            "    SELECT experiment_group, COUNT(*) AS night_orders\n"
            "    FROM orders\n"
            "    WHERE since_launch AND is_night\n"
            "    GROUP BY experiment_group\n"
            "),\n"
            "per_group AS (\n"
            "    SELECT\n"
            "        u.experiment_group,\n"
            "        u.assigned_users,\n"
            "        COALESCE(o.night_orders, 0) AS night_orders,\n"
            "        COALESCE(o.night_orders, 0)::DOUBLE / u.assigned_users AS night_orders_per_user\n"
            "    FROM group_users u\n"
            "    LEFT JOIN group_orders o ON u.experiment_group = o.experiment_group\n"
            ")\n"
            "SELECT\n"
            "    ROUND(MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END), 4) AS free_night_orders_per_user,\n"
            "    ROUND(MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END), 4) AS control_night_orders_per_user,\n"
            "    ROUND(\n"
            "        100.0 * (\n"
            "            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END)\n"
            "            / NULLIF(MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END), 0)\n"
            "            - 1.0\n"
            "        ),\n"
            "        2\n"
            "    ) AS lift_pct\n"
            "FROM per_group"
        ),
    },
    {
        "id": "q5_ontime_night_vs_day",
        "label": "On-time % night vs day",
        "description": "Percentage of delivered orders arriving within promised minutes, night vs day since launch (matches Q5).",
        "sql": (
            "SELECT\n"
            "    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,\n"
            "    COUNT(*) AS delivered_orders,\n"
            "    ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct\n"
            "FROM orders\n"
            "WHERE since_launch\n"
            "GROUP BY is_night\n"
            "ORDER BY is_night DESC"
        ),
    },
    {
        "id": "lowest_10_stores_night",
        "label": "Lowest 10 night stores",
        "description": "The 10 night-enabled stores with the fewest night orders per store-night since launch.",
        "sql": (
            "SELECT\n"
            "    store_id,\n"
            "    city,\n"
            "    COUNT(*) AS night_orders,\n"
            "    COUNT(DISTINCT order_date) AS active_nights,\n"
            "    ROUND(COUNT(*)::DOUBLE / COUNT(DISTINCT order_date), 1) AS orders_per_store_night,\n"
            "    ROUND(SUM(contribution) / COUNT(*), 2) AS contribution_per_night_order\n"
            "FROM orders\n"
            "WHERE since_launch AND is_night\n"
            "GROUP BY store_id, city\n"
            "ORDER BY orders_per_store_night ASC, store_id ASC\n"
            "LIMIT 10"
        ),
    },
]

SYSTEM_PROMPT = """You translate plain-English analytics questions about Zippto's grocery delivery data into one read-only DuckDB SELECT query.

You have access ONLY to two in-memory DuckDB tables.

TABLE 1: orders (cleaned DELIVERED orders only; duplicates, test orders, and cancelled orders are already excluded)
Columns:
- order_id (VARCHAR): unique order identifier
- customer_id (VARCHAR): customer identifier
- store_id (VARCHAR): store identifier
- rider_id (VARCHAR): rider identifier
- city (VARCHAR): one of 'Bengaluru', 'Mumbai', 'Gurugram', 'Hyderabad'
- night_enabled (BOOLEAN): whether the store operates during 00:00-04:00 IST
- experiment_group (VARCHAR): 'free_delivery' (Rs 0 night fee) or 'control' (Rs 25 night fee)
- customer_signup_date (DATE): customer signup date (all on or before 2026-08-03)
- created_at_ist (TIMESTAMP): order timestamp in IST
- order_date (DATE): order date in IST, spanning 2026-08-03 to 2026-11-22 (16 full weeks)
- ist_hour (INTEGER): IST hour 0..23 (hours 4 and 5 have 0 orders)
- hour_band (VARCHAR): one of 'Night 00-04', 'Morning 04-12', 'Afternoon 12-17', 'Evening 17-21', 'Late 21-24'
- is_night (BOOLEAN): TRUE when 00:00 <= IST < 04:00, FALSE otherwise
- since_launch (BOOLEAN): TRUE when order_date >= DATE '2026-09-28' (Week 9 onward), FALSE for pre-launch Weeks 1-8
- week (BIGINT): 1..16 (Week 1 starts Monday 2026-08-03; Launch is Week 9)
- gmv (DOUBLE): gross merchandise value in INR before discount
- discount (DOUBLE): discount amount in INR
- delivery_fee (DOUBLE): delivery fee charged in INR (Rs 15 day; Rs 0 free_delivery night; Rs 25 control night)
- promo_code (VARCHAR): promo code if applied, else NULL
- promised_minutes (INTEGER): promised delivery time in minutes
- delivered_minutes (DOUBLE): actual delivery time in minutes
- is_on_time (BOOLEAN): TRUE when delivered_minutes <= promised_minutes
- refund_amount (DOUBLE): refunded GMV in INR linked to the original order (0 if not refunded)
- is_refunded (BOOLEAN): TRUE when refund_amount > 0
- net_gmv (DOUBLE): gmv - refund_amount
- net_revenue (DOUBLE): 0.22 * (gmv - discount) + delivery_fee
- rider_cost (DOUBLE): hourly rider cost in INR for ist_hour
- packaging_cost (DOUBLE): Rs 7 per order
- night_store_cost (DOUBLE): Rs 2,300 per night-enabled store-night allocated equally across that store-night's delivered night orders (Rs 0 for day orders)
- contribution (DOUBLE): primary contribution margin = net_revenue - rider_cost - packaging_cost - night_store_cost (excludes refunds)
- contribution_refund_22pct (DOUBLE): sensitivity deducting 22% of refund_amount
- contribution_refund_100pct (DOUBLE): sensitivity deducting 100% of refund_amount

TABLE 2: assigned_users (all 42,000 experiment-assigned users, including zero-order users)
Columns:
- city (VARCHAR): 'Bengaluru', 'Mumbai', 'Gurugram', 'Hyderabad'
- experiment_group (VARCHAR): 'free_delivery' or 'control'
- assigned_users (BIGINT): count of assigned users in that city and group

BUSINESS DEFINITIONS:
- "Night" = is_night = TRUE (00:00-04:00 IST). "Day" = is_night = FALSE.
- "Since launch" = since_launch = TRUE (2026-09-28 onward, Weeks 9-16).
- AOV = SUM(gmv) / COUNT(*).
- Net GMV = SUM(net_gmv).
- Refund rate (%) = 100.0 * SUM(refund_amount) / SUM(gmv).
- On-time (%) = 100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END).
- Repeat rate (%) within a selection = 100.0 * (customers with >=2 orders) / (customers with >=1 order).
- Contribution per order = SUM(contribution) / COUNT(*). Before-store contribution = SUM(net_revenue - rider_cost - packaging_cost) / COUNT(*).
- Per-assigned-user experiment metrics (ITT) MUST divide by SUM(assigned_users) from assigned_users, NOT by distinct ordering customers.
- Lift (%) = 100.0 * (free_rate / control_rate - 1.0).

STRICT RULES:
1. Return ONLY a valid JSON object matching ONE of these two shapes:
   - Answerable: {"answerable": true, "sql": "<single DuckDB SELECT query>", "explanation": "<one concise plain-English sentence explaining what the query computes>"}
   - Not answerable: {"answerable": false, "reason": "<one concise plain-English sentence explaining what is missing from these two tables>"}
2. Set "answerable": false whenever the question asks for information NOT present in these tables, including:
   - future dates after 2026-11-22 or predictions/forecasts
   - cancelled orders, raw duplicate counts, raw UTC timestamp counts, or test orders (not in these tables)
   - weather, competitors, traffic, product SKUs/categories, basket items, customer demographics (age/gender/income/address), marketing spend, or costs outside the columns above
   - non-analytics or off-topic requests
3. Write ONE single read-only DuckDB SELECT (or WITH ... SELECT) statement only. Never write semicolons between statements, DDL/DML, PRAGMA, SET, COPY, ATTACH, or file-reading functions.
4. Prefer clean aggregations and round currency/percentages to 2 decimals (per-user rates to 4 decimals). Never return unbounded raw row dumps; use GROUP BY or LIMIT 50.
"""


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def get_ask_metadata() -> dict[str, Any]:
    """Return non-secret configuration metadata for documentation and reports."""
    return {
        "expected_model": EXPECTED_GROQ_MODEL,
        "memory_limit": ASK_MEMORY_LIMIT,
        "threads": ASK_THREADS,
        "max_rows": ASK_MAX_ROWS,
        "timeout_seconds": ASK_TIMEOUT_SECONDS,
        "max_question_chars": ASK_MAX_QUESTION_CHARS,
        "max_session_calls": ASK_MAX_SESSION_CALLS,
        "presets": [
            {"id": p["id"], "label": p["label"], "description": p["description"]}
            for p in ASK_PRESETS
        ],
    }


def create_locked_ask_connection(
    orders_path: Path = ORDERS_FACT_PATH,
    assigned_counts_path: Path = ASSIGNED_COUNTS_PATH,
    memory_limit: str = ASK_MEMORY_LIMIT,
    threads: int = ASK_THREADS,
) -> duckdb.DuckDBPyConnection:
    """Copy dashboard Parquet tables into memory and lock down DuckDB configuration.

    Order is strict:
    1. Load `orders` and `assigned_users` as real in-memory tables (not views).
    2. Disable extension auto-install/auto-load.
    3. Set `memory_limit` and `threads` BEFORE locking configuration.
    4. Set `enable_external_access = false`.
    5. Set `lock_configuration = true` last so no SQL can undo restrictions.
    """
    if not re.fullmatch(r"\d+(?:MB|GB|MiB|GiB)", str(memory_limit).strip()):
        raise ValueError(f"Invalid memory_limit specification: {memory_limit}")
    n_threads = int(threads)
    if n_threads < 1 or n_threads > 16:
        raise ValueError(f"Invalid threads value: {threads}")

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"CREATE TABLE orders AS SELECT * FROM read_parquet('{_sql_path(orders_path)}');"
        )
        con.execute(
            f"CREATE TABLE assigned_users AS SELECT * FROM read_parquet('{_sql_path(assigned_counts_path)}');"
        )
        con.execute("SET autoinstall_known_extensions = false;")
        con.execute("SET autoload_known_extensions = false;")
        con.execute(f"SET memory_limit = '{memory_limit.strip()}';")
        con.execute(f"SET threads = {n_threads};")
        con.execute("SET enable_external_access = false;")
        con.execute("SET lock_configuration = true;")
    except Exception:
        con.close()
        raise
    return con


def validate_select_sql(
    sql: str,
    con: duckdb.DuckDBPyConnection | None = None,
) -> str:
    """Validate via DuckDB's own SQL parser that `sql` is a single SELECT statement."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError("Query is empty.")

    cleaned = sql.strip()
    own_con = con is None
    parser_con = con if con is not None else duckdb.connect(":memory:")
    try:
        try:
            statements = parser_con.extract_statements(cleaned)
        except duckdb.Error as exc:
            raise SQLValidationError(
                f"SQL could not be parsed by DuckDB: {str(exc).splitlines()[0]}"
            ) from exc
    finally:
        if own_con:
            parser_con.close()

    if len(statements) != 1:
        raise SQLValidationError(
            "Only a single SELECT statement is allowed; multiple statements were rejected."
        )

    stmt_type = statements[0].type
    if stmt_type != duckdb.StatementType.SELECT:
        raise SQLValidationError(
            "Only a single SELECT query is allowed; destructive, write, or "
            "configuration statements are blocked."
        )

    return cleaned


def execute_readonly_sql(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    max_rows: int = ASK_MAX_ROWS,
    timeout_seconds: float = ASK_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate and execute a single SELECT on a cursor of the locked DuckDB connection."""
    cleaned_sql = validate_select_sql(sql, con=con)

    cur = con.cursor()
    timed_out = threading.Event()

    def _interrupt() -> None:
        timed_out.set()
        try:
            con.interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout_seconds, _interrupt)
    timer.daemon = True
    try:
        timer.start()
        cur.execute(cleaned_sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [desc[0] for desc in (cur.description or [])]
    except duckdb.InterruptException as exc:
        raise SQLTimeoutError(
            f"The query exceeded the {int(timeout_seconds)}-second time limit and was stopped."
        ) from exc
    except (duckdb.PermissionException, duckdb.InvalidInputException) as exc:
        raise SQLBlockedError(
            "This query attempted a blocked operation (such as reading external files "
            "or changing database settings)."
        ) from exc
    except duckdb.Error as exc:
        first_line = str(exc).splitlines()[0] if str(exc) else "Unknown DuckDB error."
        raise SQLExecutionError(f"DuckDB could not run the query: {first_line}") from exc
    finally:
        timer.cancel()
        cur.close()

    if timed_out.is_set():
        raise SQLTimeoutError(
            f"The query exceeded the {int(timeout_seconds)}-second time limit and was stopped."
        )

    truncated = len(rows) > max_rows
    display_rows = rows[:max_rows]
    df = pd.DataFrame(display_rows, columns=cols)

    return {
        "df": df,
        "row_count": int(len(df)),
        "truncated": bool(truncated),
        "max_rows": int(max_rows),
        "sql": cleaned_sql,
    }


def build_ask_messages(question: str) -> list[dict[str, str]]:
    """Build Groq chat messages containing ONLY schema, definitions, and the question."""
    q = (question or "").strip()
    if not q:
        raise ValueError("Please enter a question.")
    if len(q) > ASK_MAX_QUESTION_CHARS:
        raise ValueError(
            f"Question is too long ({len(q)} characters; maximum is {ASK_MAX_QUESTION_CHARS})."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
    ]


def get_groq_config(
    secrets: Mapping[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    """Read GROQ_API_KEY and GROQ_MODEL without ever logging or printing secret values."""
    if secrets is None:
        return None, None
    try:
        raw_key = secrets.get("GROQ_API_KEY") if hasattr(secrets, "get") else None
        raw_model = secrets.get("GROQ_MODEL") if hasattr(secrets, "get") else None
    except Exception:
        return None, None

    api_key = str(raw_key).strip() if raw_key is not None else ""
    model = str(raw_model).strip() if raw_model is not None else ""
    return (api_key or None), (model or None)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_model_payload(raw_text: str | None) -> dict[str, Any]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty model response.")
    cleaned = _strip_json_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, dict) or not isinstance(data.get("answerable"), bool):
        raise ValueError("Response JSON missing boolean 'answerable' field.")
    if data["answerable"]:
        sql = data.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("Answerable response missing SQL.")
        explanation = str(data.get("explanation") or "").strip()
        return {"answerable": True, "sql": sql.strip(), "explanation": explanation}
    reason = str(
        data.get("reason") or "This question cannot be answered from the available tables."
    ).strip()
    return {"answerable": False, "reason": reason}


def check_groq_model_available(
    client: Any, model: str
) -> tuple[bool, str | None]:
    """Verify via client.models.list() that the configured model is active for this key."""
    resp = client.models.list()
    model_ids = {getattr(m, "id", None) for m in (getattr(resp, "data", None) or [])}
    if model_ids and model not in model_ids:
        return (
            False,
            f"The configured Groq model '{model}' was not found on your account "
            "(it may be retired or misspelled). Update GROQ_MODEL in Streamlit secrets.",
        )
    return True, None


def generate_sql_with_groq(
    question: str,
    api_key: str,
    model: str,
    *,
    client: Any | None = None,
    check_model: bool = True,
) -> dict[str, Any]:
    """Ask Groq to translate `question` to JSON SQL payload with plain-language error mapping."""
    try:
        messages = build_ask_messages(question)
    except ValueError as exc:
        return {"status": "error", "error_kind": "invalid_input", "message": str(exc)}

    groq_client = client if client is not None else Groq(api_key=api_key, timeout=20.0)

    try:
        if check_model:
            ok_model, model_msg = check_groq_model_available(groq_client, model)
            if not ok_model:
                return {
                    "status": "error",
                    "error_kind": "model_not_found",
                    "message": model_msg,
                }

        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 1536,
        }
        if "gpt-oss" in model.lower():
            create_kwargs["reasoning_effort"] = "low"

        completion = groq_client.chat.completions.create(**create_kwargs)
    except AuthenticationError:
        return {
            "status": "error",
            "error_kind": "auth_error",
            "message": "The Groq API key was rejected. Check GROQ_API_KEY in Streamlit secrets.",
        }
    except RateLimitError:
        return {
            "status": "error",
            "error_kind": "rate_limit",
            "message": "Groq rate limit reached. Wait a moment and try again, or use a preset question.",
        }
    except NotFoundError:
        return {
            "status": "error",
            "error_kind": "model_not_found",
            "message": f"The configured Groq model '{model}' is unavailable or retired.",
        }
    except (APITimeoutError, APIConnectionError):
        return {
            "status": "error",
            "error_kind": "network_error",
            "message": "Could not reach the Groq API (network or timeout failure). Try again shortly, or use a preset question.",
        }
    except (APIStatusError, GroqError):
        return {
            "status": "error",
            "error_kind": "api_error",
            "message": "The Groq API returned an unexpected error. Try again shortly, or use a preset question.",
        }
    except Exception:
        return {
            "status": "error",
            "error_kind": "api_error",
            "message": "Could not complete the request to Groq. Try again shortly, or use a preset question.",
        }

    try:
        content = completion.choices[0].message.content
        parsed = _parse_model_payload(content)
    except Exception:
        return {
            "status": "error",
            "error_kind": "bad_json",
            "message": "The model's reply could not be read as valid SQL JSON. Try rephrasing your question.",
        }

    if not parsed["answerable"]:
        return {
            "status": "unanswerable",
            "error_kind": None,
            "message": parsed["reason"],
            "sql": None,
            "explanation": None,
        }

    return {
        "status": "ok",
        "error_kind": None,
        "message": None,
        "sql": parsed["sql"],
        "explanation": parsed["explanation"],
    }


def answer_natural_language_question(
    con: duckdb.DuckDBPyConnection,
    question: str,
    api_key: str | None,
    model: str | None,
    *,
    client: Any | None = None,
    check_model: bool = True,
    max_rows: int = ASK_MAX_ROWS,
    timeout_seconds: float = ASK_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Full Ask pipeline: validate config, call Groq for SQL, gate & execute in locked DuckDB."""
    q = (question or "").strip()
    if not q:
        return {
            "status": "error",
            "error_kind": "invalid_input",
            "message": "Enter a question or pick one of the preset questions above.",
            "question": q,
        }
    if len(q) > ASK_MAX_QUESTION_CHARS:
        return {
            "status": "error",
            "error_kind": "invalid_input",
            "message": f"Question is too long ({len(q)} characters; maximum is {ASK_MAX_QUESTION_CHARS}).",
            "question": q,
        }
    if not api_key or not model:
        return {
            "status": "error",
            "error_kind": "missing_config",
            "message": (
                "Ask with free-text questions is unavailable because GROQ_API_KEY or "
                "GROQ_MODEL is not configured in Streamlit secrets. The six preset questions still work."
            ),
            "question": q,
        }

    gen = generate_sql_with_groq(
        q, api_key, model, client=client, check_model=check_model
    )
    if gen["status"] != "ok":
        return {**gen, "question": q}

    sql = str(gen["sql"])
    explanation = str(gen["explanation"] or "")
    try:
        res = execute_readonly_sql(
            con, sql, max_rows=max_rows, timeout_seconds=timeout_seconds
        )
    except (SQLValidationError, SQLBlockedError, SQLTimeoutError, SQLExecutionError) as exc:
        return {
            "status": "error",
            "error_kind": type(exc).__name__,
            "message": str(exc),
            "sql": sql,
            "explanation": explanation,
            "question": q,
        }

    return {
        "status": "ok",
        "error_kind": None,
        "message": None,
        "question": q,
        "explanation": explanation,
        "sql": res["sql"],
        "df": res["df"],
        "row_count": res["row_count"],
        "truncated": res["truncated"],
        "max_rows": res["max_rows"],
        "is_preset": False,
    }


def run_preset_question(
    con: duckdb.DuckDBPyConnection,
    preset_id: str,
    max_rows: int = ASK_MAX_ROWS,
    timeout_seconds: float = ASK_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute one of the six offline preset queries through the exact same locked gate."""
    preset = next((p for p in ASK_PRESETS if p["id"] == preset_id), None)
    if preset is None:
        raise KeyError(f"Unknown preset id: {preset_id}")

    res = execute_readonly_sql(
        con, preset["sql"], max_rows=max_rows, timeout_seconds=timeout_seconds
    )
    return {
        "status": "ok",
        "error_kind": None,
        "message": None,
        "question": preset["label"],
        "explanation": preset["description"],
        "sql": res["sql"],
        "df": res["df"],
        "row_count": res["row_count"],
        "truncated": res["truncated"],
        "max_rows": res["max_rows"],
        "is_preset": True,
        "preset_id": preset["id"],
    }
