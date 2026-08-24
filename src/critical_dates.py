from datetime import datetime

from src.database import list_leases, get_lease


def _parse_date(value: str):
    if not value:
        return None
    fmts = ["%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%d-%m-%Y"]
    for fmt in fmts:
        try:
            return datetime.strptime(value.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None


def urgency_tier(days_remaining: int | None) -> str:
    if days_remaining is None:
        return "unknown"
    if days_remaining < 0:
        return "past"
    if days_remaining <= 30:
        return "urgent"       # red
    if days_remaining <= 90:
        return "upcoming"     # yellow
    if days_remaining <= 180:
        return "watch"        # blue
    return "future"           # green


def get_portfolio_critical_dates(lease_ids: list[str] | None = None) -> list[dict]:
    """
    Aggregates critical dates across leases.

    lease_ids: if provided, only these leases are included (lets the caller
    scope the dashboard to a chosen subset instead of every saved lease).
    If None, all saved leases are included (original behavior).
    """
    rows = []
    today = datetime.utcnow()

    all_summaries = list_leases()
    if lease_ids is not None:
        wanted = set(lease_ids)
        all_summaries = [s for s in all_summaries if s["lease_id"] in wanted]

    for lease_summary in all_summaries:
        lease = get_lease(lease_summary["lease_id"])
        if not lease:
            continue
        tenant = lease.get("parties", {}).get("tenant_legal_name", "Unknown Tenant")
        address = lease.get("property", {}).get("address", "Unknown Property")

        for cd in lease.get("critical_dates", []):
            parsed = _parse_date(cd.get("date", ""))
            days_remaining = (parsed - today).days if parsed else None
            rows.append({
                "lease_id": lease_summary["lease_id"],
                "tenant": tenant,
                "property": address,
                "event": cd.get("event", ""),
                "date": cd.get("date", ""),
                "days_remaining": days_remaining,
                "urgency": urgency_tier(days_remaining),
                "responsible_party": cd.get("responsible_party", ""),
            })

    rows.sort(key=lambda r: (r["days_remaining"] is None, r["days_remaining"] or 0))
    return rows
