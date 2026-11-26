from app.tools import create_ticket, lookup_employee


def test_lookup():
    assert "Finance" in lookup_employee.invoke({"email": "priya@acme.com"})
    assert "not found" in lookup_employee.invoke({"email": "ghost@acme.com"}).lower()

def test_duplicate_ticket_refused():
    out = create_ticket.invoke({"employee_id": "E002", "category": "vpn",
                                "priority": "medium", "summary": "VPN broken again"})
    assert "T-1001" in out   # existing open VPN ticket should be mentioned
    