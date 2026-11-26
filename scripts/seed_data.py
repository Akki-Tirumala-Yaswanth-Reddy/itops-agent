"""Create the fake company 'Acme Corp': an SQLite DB (employees, access, tickets)
and a small IT knowledge base (markdown files). Safe to re-run: it rebuilds everything."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KB = DATA / "kb"
DB = DATA / "acme.db"

EMPLOYEES = [
    # id, name, email, department, manager_email, vpn_enabled, laptop
    ("E001", "Priya Sharma", "priya@acme.com", "Finance", "ravi@acme.com", 1, "MacBook Pro 14"),
    ("E002", "Arjun Menon", "arjun@acme.com", "Engineering", "lakshmi@acme.com", 1, "ThinkPad X1"),
    ("E003", "Ravi Kumar", "ravi@acme.com", "Finance", None, 1, "MacBook Air 13"),
    ("E004", "Sneha Iyer", "sneha@acme.com", "Marketing", "kiran@acme.com", 0, "Dell XPS 13"),
    ("E005", "Lakshmi Nair", "lakshmi@acme.com", "Engineering", None, 1, "MacBook Pro 15"),
    ("E006", "Kiran Rao", "kiran@acme.com", "Marketing", None, 1, "MacBook Air 13"),
]

ACCESS = [  # employee_id, system
    ("E001", "email"), ("E001", "finance_dashboard"), ("E001", "vpn"),
    ("E002", "email"), ("E002", "github"), ("E002", "vpn"), ("E002", "prod_db_readonly"),
    ("E003", "email"), ("E003", "finance_dashboard"), ("E003", "payroll"), ("E003", "vpn"),
    ("E004", "email"), ("E004", "crm"),
    ("E005", "email"), ("E005", "github"), ("E005", "vpn"), ("E005", "prod_db_admin"),
    ("E006", "email"), ("E006", "crm"), ("E006", "vpn"),
]

TICKETS = [  # id, employee_id, category, priority, status, summary
    ("T-1001", "E002", "vpn", "medium", "open", "VPN disconnects every 10 minutes on home Wi-Fi"),
    ("T-1002", "E004", "hardware", "low", "open", "Laptop battery drains fast"),
    ("T-1003", "E001", "access", "high", "resolved", "Needed payroll read access for audit"),
    ("T-1004", "E006", "password", "medium", "open", "Locked out after password reset"),
]

KB_DOCS = {
    "vpn_troubleshooting.md": """# VPN troubleshooting (GlobalConnect client)
1. Check the employee has VPN enabled in the directory. If not, it needs an access request.
2. Restart the GlobalConnect client and sign in again with SSO.
3. Error 'TLS handshake failed': update the client to v6.2 or later.
4. Disconnects every few minutes: switch Wi-Fi band to 5 GHz or use a wired connection; disable 'Private Wi-Fi Address' on macOS for that network.
5. Still failing after steps 1-4: create a ticket in category 'vpn' with priority 'medium'.""",
    "access_request_policy.md": """# Access request policy
- Any new system access must be approved by the employee's manager AND IT.
- finance_dashboard and payroll: only Finance department employees may be granted access.
- prod_db_admin: only Engineering, and only with a linked ticket.
- IT agents must never grant access without human approval.
- Access to the same system cannot be granted twice; check existing access first.""",
    "password_reset.md": """# Password reset and account lockout
1. Accounts lock for 30 minutes after 5 failed sign-ins.
2. Employees can self-reset at https://id.acme.com/reset.
3. If locked out after a reset, wait 30 minutes, then clear saved passwords in the browser and on the phone mail app.
4. If still locked, create a ticket in category 'password' with priority 'medium'.""",
    "laptop_performance.md": """# Slow laptop / battery issues
1. Restart the laptop (many issues clear after a restart).
2. Check for OS updates.
3. macOS: check Activity Monitor > Energy for apps using a lot of power.
4. Battery health below 80%: create a 'hardware' ticket for a replacement, priority 'low'.""",
    "ticket_policy.md": """# Ticket policy
- Categories: vpn, access, password, hardware, software, other.
- Priorities: low, medium, high. Use 'high' only if the employee cannot work at all.
- Before creating a ticket, check for an existing open ticket on the same issue for that employee; do not create duplicates.
- Closing a ticket requires human approval.""",
}


def seed() -> None:
    KB.mkdir(parents=True, exist_ok=True)
    for name, text in KB_DOCS.items():
        (KB / name).write_text(text + "\n")

    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
        CREATE TABLE employees (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
            department TEXT NOT NULL, manager_email TEXT, vpn_enabled INTEGER NOT NULL,
            laptop TEXT);
        CREATE TABLE access (
            employee_id TEXT NOT NULL REFERENCES employees(id), system TEXT NOT NULL,
            PRIMARY KEY (employee_id, system));
        CREATE TABLE tickets (
            id TEXT PRIMARY KEY, employee_id TEXT NOT NULL REFERENCES employees(id),
            category TEXT NOT NULL, priority TEXT NOT NULL, status TEXT NOT NULL,
            summary TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    """)
    con.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?)", EMPLOYEES)
    con.executemany("INSERT INTO access VALUES (?,?)", ACCESS)
    con.executemany(
        "INSERT INTO tickets (id, employee_id, category, priority, status, summary) VALUES (?,?,?,?,?,?)",
        TICKETS)
    con.commit()
    con.close()
    print(f"Seeded {DB} and {len(KB_DOCS)} KB docs in {KB}")


if __name__ == "__main__":
    seed()