from datetime import datetime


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


def run_validation(data: dict) -> list[dict]:
    """Returns a list of additional risk_summary entries (dicts) to append."""
    flags = []

    term = data.get("term", {})
    commencement = _parse_date(term.get("commencement_date", ""))
    expiration = _parse_date(term.get("expiration_date", ""))

    if commencement and expiration and commencement >= expiration:
        flags.append({
            "flag": "Term commencement date is on or after expiration date -- likely "
                    "an extraction error or a genuine document issue.",
            "severity": "high",
            "clause_reference": "Term",
        })

    if not commencement:
        flags.append({
            "flag": "Commencement date missing or unparseable -- verify manually.",
            "severity": "medium",
            "clause_reference": "Term",
        })

    if not expiration:
        flags.append({
            "flag": "Expiration date missing or unparseable -- verify manually.",
            "severity": "medium",
            "clause_reference": "Term",
        })

    # Renewal notice deadlines should fall before expiration
    for option in data.get("renewal_options", []):
        deadline = _parse_date(option.get("notice_deadline", ""))
        if deadline and expiration and deadline >= expiration:
            flags.append({
                "flag": f"Renewal option {option.get('option_number', '?')} notice deadline "
                        f"is on or after lease expiration -- check dates.",
                "severity": "high",
                "clause_reference": "Renewal Options",
            })
        if not deadline:
            flags.append({
                "flag": f"Renewal option {option.get('option_number', '?')} has no parseable "
                        f"notice deadline -- verify manually, this is a common missed deadline.",
                "severity": "medium",
                "clause_reference": "Renewal Options",
            })

    # CAM with no cap is a common negotiation risk worth flagging
    cam = data.get("cam", {})
    if cam.get("structure") == "pro_rata_actual" and not cam.get("cap_details"):
        flags.append({
            "flag": "CAM is pro-rata of actual costs with no cap mentioned -- uncapped "
                    "CAM exposure.",
            "severity": "medium",
            "clause_reference": "CAM",
        })

    # Rent schedule sanity: at least one period should exist
    if not data.get("rent_schedule"):
        flags.append({
            "flag": "No rent schedule periods extracted -- verify base rent manually.",
            "severity": "high",
            "clause_reference": "Rent",
        })

    return flags


def apply_validation(data: dict) -> dict:
    extra_flags = run_validation(data)
    existing = data.get("risk_summary", [])
    data["risk_summary"] = existing + extra_flags
    return data
