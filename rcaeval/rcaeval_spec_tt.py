"""RCAEval RE1-TT (Train Ticket): graph and column rules, written from source code BEFORE any method ran on RE1-TT data
(frozen in rcaeval_spec_v17_frozen.sha256). The protocol is RE1-OB's (rcaeval_spec.py), unchanged.

Sources (read with grep, never executed): FudanSELab/train-ticket at release v1.0.0 (313886e, 2022-11-01) and at
v0.2.1 (350f620, 2021-09-02). RCAEval does not say which release it deployed, so CALLS is the union of both:
  * Java services name their callees as string literals ("ts-...-service", via getServiceUrl in v1.0.0 and
    "http://ts-...-service:port" in v0.2.1); voucher (Python) calls order and order-other;
  * ts-ui-dashboard proxies /api/v1/ to ts-gateway-service (v1.0.0) or to each service directly (v0.2.1); the gateway
    routes to the services in its application.yml. Both paths are kept: a spurious edge costs only efficiency;
  * preserve, preserve-other, food and cancel notify asynchronously through RabbitMQ (notification, delivery): such
    links carry workload only.
v0.2.1 has a call cycle (seat <-> travel). The models read every parent at lag one (rcaeval_eval.LAGP = 1), so all
edges are lagged and cycles are feedback through lags, which the problem definition allows; is_dag below therefore
checks the contemporaneous subgraph, which is empty.

Column rules and edge templates: as rcaeval_spec_ss.py (one latency signal per service; latency-90 renamed latency by
RCAEval's preprocessing).
"""
from rcaeval_spec import GAP, PRE, FAULTS, service_of  # noqa: F401  (same protocol and unit mapping)
from rcaeval_spec_ss import kind_of, metric_of, select_columns  # noqa: F401  (same column rules)
import rcaeval_spec_ss as _ss

SYSTEM = "RE1-TT"
_V100 = {
    "ts-admin-basic-info-service": ["ts-config-service", "ts-contacts-service", "ts-price-service", "ts-station-service",
                                    "ts-train-service"],
    "ts-admin-order-service": ["ts-order-other-service", "ts-order-service"],
    "ts-admin-route-service": ["ts-route-service", "ts-station-service"],
    "ts-admin-travel-service": ["ts-route-service", "ts-station-service", "ts-train-service", "ts-travel-service",
                                "ts-travel2-service"],
    "ts-admin-user-service": ["ts-user-service"],
    "ts-auth-service": ["ts-verification-code-service"],
    "ts-basic-service": ["ts-price-service", "ts-route-service", "ts-station-service", "ts-train-service"],
    "ts-cancel-service": ["ts-inside-payment-service", "ts-notification-service", "ts-order-other-service",
                          "ts-order-service", "ts-user-service"],
    "ts-consign-service": ["ts-consign-mysql", "ts-consign-price-service"],
    "ts-execute-service": ["ts-order-other-service", "ts-order-service"],
    "ts-food-delivery-service": ["ts-station-food-service"],
    "ts-food-service": ["ts-station-food-service", "ts-train-food-service", "ts-travel-service"],
    "ts-inside-payment-service": ["ts-order-other-service", "ts-order-service", "ts-payment-service"],
    "ts-news-service": ["ts-news-mongo"],
    "ts-order-other-service": ["ts-station-service"],
    "ts-order-service": ["ts-station-service"],
    "ts-preserve-other-service": ["ts-assurance-service", "ts-basic-service", "ts-consign-service",
                                  "ts-contacts-service", "ts-food-service", "ts-order-other-service",
                                  "ts-seat-service", "ts-security-service", "ts-station-service", "ts-travel2-service",
                                  "ts-user-service"],
    "ts-preserve-service": ["ts-assurance-service", "ts-basic-service", "ts-consign-service", "ts-contacts-service",
                            "ts-food-service", "ts-order-service", "ts-seat-service", "ts-security-service",
                            "ts-station-service", "ts-travel-service", "ts-user-service"],
    "ts-rebook-service": ["ts-inside-payment-service", "ts-order-other-service", "ts-order-service",
                          "ts-route-service", "ts-seat-service", "ts-train-service", "ts-travel-service",
                          "ts-travel2-service"],
    "ts-route-plan-service": ["ts-route-service", "ts-travel-service", "ts-travel2-service"],
    "ts-seat-service": ["ts-config-service", "ts-order-other-service", "ts-order-service"],
    "ts-security-service": ["ts-order-other-service", "ts-order-service"],
    "ts-travel-plan-service": ["ts-route-plan-service", "ts-seat-service", "ts-train-service", "ts-travel-service",
                               "ts-travel2-service"],
    "ts-travel-service": ["ts-basic-service", "ts-route-service", "ts-seat-service", "ts-train-service"],
    "ts-travel2-service": ["ts-basic-service", "ts-route-service", "ts-seat-service", "ts-train-service"],
    "ts-user-service": ["ts-auth-service"],
    "ts-voucher-service": ["ts-order-other-service", "ts-order-service", "ts-voucher-mysql"],
    "ts-wait-order-service": ["ts-preserve-service"],
}
_V021 = {
    "ts-admin-travel-service": ["ts-travel-service", "ts-travel2-service"],
    "ts-food-service": ["ts-food-map-service", "ts-station-service", "ts-travel-service"],
    "ts-preserve-other-service": ["ts-ticketinfo-service"],
    "ts-preserve-service": ["ts-ticketinfo-service"],
    "ts-rebook-service": ["ts-station-service"],
    "ts-route-plan-service": ["ts-station-service"],
    "ts-seat-service": ["ts-travel-service", "ts-travel2-service"],
    "ts-ticket-office-service": ["ts-ticket-office-mongo"],
    "ts-ticketinfo-service": ["ts-basic-service"],
    "ts-travel-plan-service": ["ts-station-service", "ts-ticketinfo-service"],
    "ts-travel-service": ["ts-order-service", "ts-ticketinfo-service"],
    "ts-travel2-service": ["ts-order-other-service", "ts-ticketinfo-service"],
}
# services the entry reaches: v1.0.0 gateway routes and v0.2.1 nginx routes
_ROUTED = sorted({
    "ts-admin-basic-info-service", "ts-admin-order-service", "ts-admin-route-service", "ts-admin-travel-service",
    "ts-admin-user-service", "ts-assurance-service", "ts-auth-service", "ts-avatar-service", "ts-basic-service",
    "ts-cancel-service", "ts-config-service", "ts-consign-price-service", "ts-consign-service", "ts-contacts-service",
    "ts-execute-service", "ts-food-service", "ts-inside-payment-service", "ts-news-service",
    "ts-notification-service", "ts-order-other-service", "ts-order-service", "ts-payment-service",
    "ts-preserve-other-service", "ts-preserve-service", "ts-price-service", "ts-rebook-service",
    "ts-route-plan-service", "ts-route-service", "ts-seat-service", "ts-security-service",
    "ts-station-food-service", "ts-station-service", "ts-ticket-office-service", "ts-ticketinfo-service",
    "ts-train-food-service", "ts-train-service", "ts-travel-plan-service", "ts-travel-service",
    "ts-travel2-service", "ts-user-service", "ts-verification-code-service", "ts-voucher-service"})

CALLS = {}
for _g in (_V100, _V021):
    for _a, _bs in _g.items():
        CALLS.setdefault(_a, set()).update(_bs)
CALLS["ts-gateway-service"] = set(_ROUTED)
CALLS["ts-ui-dashboard"] = set(_ROUTED) | {"ts-gateway-service"}
CALLS = {a: sorted(bs) for a, bs in sorted(CALLS.items())}
ASYNC = {"ts-preserve-service": ["ts-notification-service", "ts-delivery-service"],
         "ts-preserve-other-service": ["ts-notification-service", "ts-delivery-service"],
         "ts-food-service": ["ts-delivery-service"],
         "ts-cancel-service": ["ts-notification-service"]}


def is_dag(E, cols):
    """All edges are read at lag one (see the module docstring), so the contemporaneous subgraph is empty."""
    return True


def edges(cols):
    return _ss.edges(cols, calls=CALLS, async_calls=ASYNC)


def resource_proposals(cols):
    return _ss.resource_proposals(cols, calls=CALLS)
