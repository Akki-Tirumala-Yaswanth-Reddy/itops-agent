import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB = DATA / "acme.db"
KB = DATA / "kb"


def _connect() -> sqlite3.Connection:
    """Open a connection whose rows can be read by column name."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    # SQLite ignores REFERENCES constraints unless this is switched on per connection.
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _employee_exists(conn: sqlite3.Connection, employee_id: str) -> bool:
    return conn.execute("SELECT 1 FROM employees WHERE id = ?", (employee_id,)).fetchone() is not None


def _employee_not_found(employee_id: str) -> str:
    msg = f"Employee not found: no employee with id '{employee_id}'."
    if "@" in employee_id:
        msg += " Email is provided as employee_id. Use it as email argument to call lookup_employee tool."
    return msg


def _as_json(row: sqlite3.Row) -> str:
    return json.dumps(dict(row))


@tool
def lookup_employee(employee_id: str | None = None, email: str | None = None) -> str:
    """
    Get an employee's details (id, name, email, department, manager email, VPN status, laptop)
    from the database using their employee_id or email address.
    Use this whenever you only have an employee_id or email and need the employee details.
    Provide at least one of employee_id or email.
    """
    if email and email.strip():
        query = "SELECT * FROM employees WHERE LOWER(email) = LOWER(?)"
        value, label = email.strip(), f"email {email}"
    elif employee_id and employee_id.strip():
        query = "SELECT * FROM employees WHERE id = ?"
        value, label = employee_id.strip(), f"id {employee_id}"
    else:
        return "Provide at least one of employee_id or email."

    try:
        with closing(_connect()) as conn:
            row = conn.execute(query, (value,)).fetchone()
    except sqlite3.Error as e:
        return f"Database error while looking up employee: {e!s}"
    if row is None:
        return f"Employee not found: no match for {label}."
    return _as_json(row)


@tool
def get_employee_access(employee_id: str) -> str:
    """
    Get the list of systems an employee currently has access to.
    Takes the employee id (e.g. 'E001'), not the email.
    """
    employee_id = employee_id.strip()
    try:
        with closing(_connect()) as conn:
            if not _employee_exists(conn, employee_id):
                return _employee_not_found(employee_id)
            rows = conn.execute(
                "SELECT system FROM access WHERE employee_id = ?", (employee_id,)
            ).fetchall()
    except sqlite3.Error as e:
        return f"Database error while fetching access: {e!s}"
    if not rows:
        return f"Employee {employee_id} exists but does not have access to any systems."
    return ", ".join(r["system"] for r in rows)


@tool
def get_tickets(employee_id: str, status: Literal["open", "resolved"] | None = None) -> str:
    """
    Get the support tickets raised by an employee (takes the employee id, e.g. 'E001').
    Optionally filter by status.
    """
    employee_id = employee_id.strip()
    query = "SELECT id, category, priority, status, summary FROM tickets WHERE employee_id = ?"
    params: list[str] = [employee_id]
    if status:
        query += " AND status = ?"
        params.append(status)

    try:
        with closing(_connect()) as conn:
            if not _employee_exists(conn, employee_id):
                return _employee_not_found(employee_id)
            rows = conn.execute(query, params).fetchall()
    except sqlite3.Error as e:
        return f"Database error while getting tickets: {e!s}"

    if not rows:
        suffix = f" with status '{status}'" if status else ""
        return f"Employee {employee_id} exists but has no tickets{suffix}."
    return "\n".join(_as_json(r) for r in rows)


@tool
def create_ticket(
    employee_id: str,
    category: Literal["vpn", "access", "password", "hardware", "software", "other"],
    priority: Literal["low", "medium", "high"],
    summary: str,
) -> str:
    """
    Create a new support ticket for an employee (takes the employee id, e.g. 'E001').
    Will not work if the employee already has an open ticket in the same category,
    to avoid duplicates. Use priority 'high' only if the employee cannot work at all.
    """
    employee_id = employee_id.strip()
    summary = summary.strip()
    if not summary:
        return "Cannot create a ticket without a summary."

    try:
        with closing(_connect()) as conn, conn:
            if not _employee_exists(conn, employee_id):
                return _employee_not_found(employee_id)

            existing = conn.execute(
                "SELECT id, summary FROM tickets "
                "WHERE employee_id = ? AND category = ? AND status = 'open'",
                (employee_id, category),
            ).fetchone()
            if existing is not None:
                return (
                    f"Not created: {employee_id} already has open ticket "
                    f"{existing['id']} in category '{category}' ({existing['summary']})."
                )

            next_number = conn.execute(
                "SELECT COALESCE(MAX(CAST(SUBSTR(id, 3) AS INTEGER)), 1000) + 1 FROM tickets"
            ).fetchone()[0] # coalesce allows searching the index if present, lower directly searches the table
            ticket_id = f"T-{next_number}"

            conn.execute(
                "INSERT INTO tickets (id, employee_id, category, priority, status, summary) "
                "VALUES (?, ?, ?, ?, 'open', ?)",
                (ticket_id, employee_id, category, priority, summary),
            )
    except sqlite3.Error as e:
        return f"Database error while creating ticket: {e!s}"
    return f"Created ticket {ticket_id} ({category}, {priority}) for {employee_id}."


_STOP_WORDS = frozenset(
    ["the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "had", "not", "but", "can", "how", "what", "who", "when", "why", "where", "does", "did", "you", "your", "our", "out", "any", "all", "too", "get", "got"]
)


def _stem(word: str) -> str:
    """Crude suffix stripping so 'disconnects' and 'disconnecting' both become 'disconnect'."""
    for suffix in ("ing", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    """Lowercase, stemmed words of 3+ characters, minus common stop words."""
    return [
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) >= 3 and w not in _STOP_WORDS
    ]


@tool
def search_kb(query: str) -> str:
    """
    Search the IT knowledge base (troubleshooting guides and company policies)
    and return the text of the 1-2 most relevant articles.
    Use it before answering how-to or policy questions, e.g. 'vpn disconnects',
    'who can get payroll access', 'locked out after password reset'.
    """
    query_words = set(_tokens(query))
    if not query_words:
        return "Provide a search query with at least one meaningful word."
    if not KB.is_dir():
        return f"Knowledge base not found at {KB}. Run scripts/seed_data.py."

    scored: list[tuple[int, int, str, str]] = []
    for path in sorted(KB.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        tokens = _tokens(text)
        found = query_words & set(tokens)  # distinct query words present in the article
        if found:
            hits = sum(tokens.count(w) for w in found)  # tie-breaker: how often they appear
            scored.append((len(found), hits, path.name, text))

    if not scored:
        return f"No knowledge base articles matched '{query}'."

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return "\n\n".join(f"=== {name} ===\n{text}" for _, _, name, text in scored[:2])


ALL_TOOLS = [lookup_employee, get_employee_access, get_tickets, create_ticket, search_kb]