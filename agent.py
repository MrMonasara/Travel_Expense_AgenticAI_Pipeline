# agent.py
import os
import re
import sys
import json
from decimal import Decimal
from dataclasses import dataclass
from datetime import datetime
from difflib import get_close_matches
from pypdf import PdfReader
from dotenv import load_dotenv
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

# CONFIGURATION

load_dotenv()

BACKEND_BASE = "https://agents-workshop-backend.cfapps.eu10-004.hana.ondemand.com"
BACKEND_USER = "agentsworkshopbackend"
BACKEND_PASS = "bowseS-caqne6-satmus"

# DATA MODELS

@dataclass
class InvoiceItem:
    date: str
    type: str
    details: str
    amount: Decimal


@dataclass
class ExpenseReport:
    created_on: str
    employee_name: str
    employee_id: str
    department: str
    destination: str
    time_period: str
    ticket_id: int
    invoices: list
    allowances: Decimal
    transportation: Decimal
    accommodation: Decimal
    reported_total: Decimal


# PDF EXTRACTION

def extract_text_from_pdf(pdf_path: str) -> str:
    print("Extracting PDF text...")
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


logging.getLogger("pypdf").setLevel(logging.ERROR)


# PARSE THE EXPENSE REPORT

def parse_expense_report(text: str) -> ExpenseReport:
    from decimal import Decimal

    def grab(pattern, flags=0):
        m = re.search(pattern, text, flags)
        return m.group(1).strip() if m else None

    created_on = grab(r"Created on:\s*(\d{4}-\d{2}-\d{2})", flags=re.I)
    department = grab(r"Department:\s*(.+)", flags=re.I)

    destination = grab(
        r"Destination:\s*(.*?)\s*Time Period",
        flags=re.I | re.S
    )
    if not destination:
        destination = grab(r"Destination:\s*(.+)", flags=re.I)

    
    time_period = grab(
        r"Summary\s+Time Period\s*(\d{4}-\d{2}-\d{2}.*?\d{4}-\d{2}-\d{2})",
        flags=re.I | re.S
    )
    if not time_period:
        
        time_period = grab(
            r"Time Period:\s*(\d{4}-\d{2}-\d{2}.*?\d{4}-\d{2}-\d{2})",
            flags=re.I | re.S
        )
        
    if time_period:
        time_period = time_period.replace("\u2013", "-").strip()


    ticket_id_str = grab(r"Ticket ID:\s*(\d+)", flags=re.I)
    ticket_id = int(ticket_id_str) if ticket_id_str else None

    
    m = re.search(r"([A-Za-z\.\- ]+)\s*\(?Employee ID:\s*(\d+)\)?", text, re.I)
    employee_name = m.group(1).strip() if m else ""
    employee_id = m.group(2).strip() if m else ""

    
    invoices = []

    invoice_pattern = re.compile(
        r"(\d{4}-\d{2}-\d{2})\s+"                     
        r"(Transport|Accommodation|Meal|Other)\s+"    
        r"(.*?)\s+"                                   
        r"([0-9,]+\.\d{2})",                         
        re.I
    )

    matches = invoice_pattern.findall(text)

    for date, type_, details, amount_str in matches:
        amount = Decimal(amount_str.replace(",", ""))
        details = details.replace("\u2013", "-").replace("\u2014", "-").strip()

        invoices.append(
            InvoiceItem(
                date=date,
                type=type_,
                details=details.strip(),
                amount=amount
            )
        )

    def money(label):
        m = re.search(fr"{label}\s*([0-9,]+\.\d+)", text, re.I)
        return Decimal(m.group(1).replace(",", "")) if m else Decimal("0")

    allowances = money("Allowances")
    transportation = money("Transportation Details")
    accommodation = money("Accommodation")
    total = money("TOTAL")

    return ExpenseReport(
        created_on=created_on,
        employee_name=employee_name,
        employee_id=employee_id,
        department=department,
        destination=destination,
        time_period=time_period,
        ticket_id=ticket_id,
        invoices=invoices,
        allowances=allowances,
        transportation=transportation,
        accommodation=accommodation,
        reported_total=total
    )


# CHUNKING

def chunk_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)


# BACKEND HELPERS

def backend_request(path, method="GET", params=None, data=None, json=None):
    url = BACKEND_BASE.rstrip("/") + "/" + path.lstrip("/")
    auth = (BACKEND_USER, BACKEND_PASS)

    if method == "GET":
        return requests.get(url, auth=auth, params=params)

    if method == "PUT":
        return requests.put(url, auth=auth, json=json)

    raise ValueError("Unsupported HTTP method: " + method)


# CHECK IF TICKET EXISTS

def check_ticket_exists(ticket_id):
    """Check if ticket exists using GET /travelTicket?ticketID=xxx"""

    r = backend_request(
        "/travelTicket",
        method="GET",
        params={"ticketID": ticket_id}
    )

    if r.status_code == 200:
        return True, r.json()

    print(f"[WARN] Ticket not found → {r.text}")
    return False, None


def clean_destination(dest: str) -> str:
    if not dest:
        return dest

    parts = [p.strip() for p in dest.split(",") if p.strip()]

    for p in parts:
        if not any(ch.isdigit() for ch in p):
            return p
    return parts[0]


def normalize_destination(dest: str):
    if not dest:
        return None

    dest = dest.lower()

    
    if "manhattan" in dest:
        return "Manhattan"
    if "new york" in dest or "ny " in dest or "nyc" in dest:
        return "New York"
    if "hudson yards" in dest:
        return "New York"

    parts = re.split(r"[,\-]", dest)
    for p in parts:
        p = p.strip()
        if p and len(p) > 2:
            return p

    return dest


def match_city_dynamic(destination: str, allowances: dict):
    """
    Match destination text to the closest city from backend /allowances.
    SPECIAL HANDLING for Manhattan / New York so it doesn't wrongly pick Seattle.
    """

    if not destination or not allowances:
        return None

    dest = destination.lower()
    cities = list(allowances.keys())
    cities_lower = [c.lower() for c in cities]

    
    if any(token in dest for token in ["manhattan", "new york", "nyc", " ny "]):
        for i, city_lower in enumerate(cities_lower):
            if any(token in city_lower for token in ["new york", "manhattan", "nyc"]):
                return cities[i]

    
    norm = normalize_destination(destination)
    if norm:
        norm_lower = norm.lower()
        
        for i, city_lower in enumerate(cities_lower):
            if city_lower == norm_lower:
                return cities[i]
        
        for i, city_lower in enumerate(cities_lower):
            if norm_lower in city_lower or city_lower in norm_lower:
                return cities[i]

    
    close = get_close_matches(dest, cities_lower, n=1, cutoff=0.3)
    if close:
        return cities[cities_lower.index(close[0])]


    tokens = dest.replace(",", " ").replace("-", " ").split()
    for t in tokens:
        close = get_close_matches(t, cities_lower, n=1, cutoff=0.4)
        if close:
            return cities[cities_lower.index(close[0])]

    
    for city in cities:
        if city.lower() in dest or dest in city.lower():
            return city

    print(f"[WARN] No confident city match found for '{destination}'")
    return None


# UPDATE TICKET (APPROVE / REJECT)

def update_ticket(report, approve, comment):
    begin_date = None
    end_date = None

    if getattr(report, "time_period", None):
        m = re.search(r"(\d{4}-\d{2}-\d{2}).*?(\d{4}-\d{2}-\d{2})", report.time_period)
        if m:
            begin_date = f"{m.group(1)}T00:00:00"
            end_date = f"{m.group(2)}T00:00:00"

    invoices_payload = []
    for idx, inv in enumerate(report.invoices, start=1):
        invoices_payload.append({
            "invoiceID": idx,
            "amount": float(inv.amount),
            "description": inv.details
        })

    ticket_status = "APPROVED" if approve else "REJECTED"

    
    mie_daily_rate = getattr(report, "mie_daily_rate", None)

    payload = {
        "ticketID": report.ticket_id,
        "ticketStatus": ticket_status,
        "comment": comment,
        "beginDate": begin_date,
        "endDate": end_date,
        "travelDestination": report.destination.strip() if report.destination else None,
        "dailyMIEAllowance": float(mie_daily_rate) if mie_daily_rate is not None else None,
        "invoices": invoices_payload
    }

    print("\n[SENDING TO BACKEND]")
    print(json.dumps(payload, indent=2))

    try:
        r = backend_request("/travelTicket", method="PUT", json=payload)
    except Exception as e:
        print(f"[ERROR] Backend request failed: {e}")
        return False, "/travelTicket"

    if r.status_code in (200, 201, 204):
        print(f"[INFO] Ticket updated successfully → {ticket_status}")
        return True, "/travelTicket"

    print(f"[ERROR] Backend update failed ({r.status_code}) → {r.text}")
    return False, "/travelTicket"


# MAIN AGENT LOGIC


def run_agent(pdf_path):

    raw_text = extract_text_from_pdf(pdf_path)
    print(raw_text)

    report = parse_expense_report(raw_text)

    print("\n Parsed report summary:")
    print(json.dumps({
        "Employee": report.employee_name,
        "Ticket ID": report.ticket_id,
        "Total": str(report.reported_total),
        "Destination": report.destination,
        "Time Period": report.time_period
    }, indent=2))

    chunks = chunk_text(raw_text)
    checks = {}

    calc_total = sum(i.amount for i in report.invoices)
    checks["total_correct"] = abs(calc_total - report.reported_total) < Decimal("0.01")

    exists, info = check_ticket_exists(report.ticket_id)
    checks["ticket_exists"] = exists

    mie_rate = None
    mie_total_needed = None

    m = None
    if report.time_period:
        m = re.search(r"(\d{4}-\d{2}-\d{2}).*?(\d{4}-\d{2}-\d{2})", report.time_period)

    if m:
        d1, d2 = m.group(1), m.group(2)

        r_allow = requests.get(BACKEND_BASE + "/allowances", auth=(BACKEND_USER, BACKEND_PASS))
        allowances_dict = r_allow.json()

        matched_city = match_city_dynamic(report.destination, allowances_dict)
        print(f"\n Fuzzy matched destination → {matched_city}")

        if matched_city:
            mie_rate = Decimal(str(allowances_dict[matched_city]))

            days = (datetime.fromisoformat(d2) - datetime.fromisoformat(d1)).days + 1
            mie_total_needed = mie_rate * days

            setattr(report, "mie_daily_rate", mie_rate)
        else:
            print("[WARN] No M&IE rate computed due to missing city match.")

    if mie_total_needed is not None:
        if report.allowances and report.allowances > 0:
            checks["mie_ok"] = abs(report.allowances - mie_total_needed) < Decimal("0.01")
        else:
            checks["mie_ok"] = True
    else:
        checks["mie_ok"] = None

    approve = (
        checks["total_correct"] and
        checks["ticket_exists"] and
        (checks["mie_ok"] is True)
    )

    comment = (
        "Approved: all checks passed."
        if approve else
        "Rejected: one or more validations failed (M&IE or totals)."
    )

    print("\n Checks:")
    print(json.dumps(checks, indent=2))
    print(f"\n FINAL DECISION = {'APPROVE' if approve else 'REJECT'}")

    try:
        ticket_debug = backend_request("/travelTicket", method="GET", params={"ticketID": report.ticket_id})
        print("\n Existing ticket structure:", ticket_debug.text)
    except Exception as e:
        print(" Could not fetch existing ticket:", e)

    ok, ep = update_ticket(report, approve, comment)
    print(f" Ticket update: {ok}, endpoint used: {ep}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python agent.py path/to/pdf")
        sys.exit(1)

    run_agent(sys.argv[1])
