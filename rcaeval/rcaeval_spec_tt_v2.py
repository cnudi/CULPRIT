"""RCAEval RE1-TT (Train Ticket), spec v2: the v17 call graph (rcaeval_spec_tt.py: CALLS, ASYNC) plus each service's
own database, with the v2 column rules and edge templates of rcaeval_prep_v2.py (see its docstring for why v2 exists
and how it was written). The protocol is RE1-OB's (rcaeval_spec.py), unchanged.

Databases. RE1-TT's columns name MongoDB containers (ts-auth-mongo, ...), as Train Ticket v0.2.1 deploys them, so the
database links are read from v0.2.1 (FudanSELab/train-ticket @ 350f620, read with grep, never executed): each
service's application.yml / application.yaml names its MongoDB host; ts-ticket-office-service (bin/db.js) and
ts-voucher-service (server.py, MySQL) name theirs in code (both already in v17's CALLS).
"""
from rcaeval_spec import GAP, PRE, FAULTS, service_of  # noqa: F401  (same protocol and unit mapping)
from rcaeval_spec_tt import ASYNC, is_dag  # noqa: F401  (lagged edges: see rcaeval_spec_tt.py)
from rcaeval_spec_tt import CALLS as _CALLS_V17
import rcaeval_prep_v2 as _v2

SYSTEM = "RE1-TT"
REPORT = _v2.REPORT
DB = {s: s.replace("-service", "-mongo") for s in (
    "ts-assurance-service", "ts-auth-service", "ts-config-service", "ts-consign-price-service", "ts-consign-service",
    "ts-contacts-service", "ts-delivery-service", "ts-food-map-service", "ts-food-service",
    "ts-inside-payment-service", "ts-notification-service", "ts-order-other-service", "ts-order-service",
    "ts-payment-service", "ts-preserve-other-service", "ts-preserve-service", "ts-price-service", "ts-route-service",
    "ts-security-service", "ts-station-service", "ts-train-service", "ts-travel-service", "ts-travel2-service",
    "ts-user-service")}
DB.update({"ts-ticket-office-service": "ts-ticket-office-mongo", "ts-voucher-service": "ts-voucher-mysql"})
CALLS = {a: sorted(set(bs)) for a, bs in _CALLS_V17.items()}
for _s, _db in DB.items():
    CALLS[_s] = sorted(set(CALLS.get(_s, [])) | {_db})
CALLS = dict(sorted(CALLS.items()))


def prepare(cases, common):
    return _v2.prepare(cases, common, PRE, SYSTEM)


def edges(cols):
    return _v2.edges(cols, CALLS, ASYNC)


def resource_proposals(cols):
    return _v2.resource_proposals(cols, CALLS)
