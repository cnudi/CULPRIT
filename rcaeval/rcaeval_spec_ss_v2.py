"""RCAEval RE1-SS (Sock Shop), spec v2: the v17 call graph (rcaeval_spec_ss.py: CALLS, ASYNC, unchanged) with the
v2 column rules and edge templates of rcaeval_prep_v2.py (see its docstring for why v2 exists and how it was written).
The protocol is RE1-OB's (rcaeval_spec.py), unchanged.
"""
from rcaeval_spec import GAP, PRE, FAULTS, is_dag, service_of  # noqa: F401  (same protocol, unit mapping, DAG check)
from rcaeval_spec_ss import ASYNC, CALLS  # noqa: F401  (the v17 call graph, unchanged)
import rcaeval_prep_v2 as _v2

SYSTEM = "RE1-SS"
REPORT = _v2.REPORT


def prepare(cases, common):
    return _v2.prepare(cases, common, PRE, SYSTEM)


def edges(cols):
    return _v2.edges(cols, CALLS, ASYNC)


def resource_proposals(cols):
    return _v2.resource_proposals(cols, CALLS)
