"""Network troubleshooting scenario definitions.

Each scenario represents a realistic network failure mode with a known
root cause, diagnostic steps, and expected solution. Scenarios are used
as evaluation inputs for the mock LLM backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Difficulty(Enum):
    """Scenario difficulty level."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass(frozen=True)
class DiagnosticStep:
    """A single diagnostic step in a troubleshooting workflow."""

    command: str
    expected_output: str
    explanation: str


@dataclass(frozen=True)
class Scenario:
    """A network troubleshooting scenario.

    Attributes:
        scenario_id: Unique identifier (e.g., NET-001).
        title: Short description of the symptom.
        description: Detailed problem statement presented to the model.
        root_cause: The actual root cause (ground truth).
        difficulty: Difficulty classification.
        diagnostic_steps: Ordered steps to diagnose the issue.
        solution: The correct remediation.
        keywords: Terms that should appear in a correct diagnosis.
    """

    scenario_id: str
    title: str
    description: str
    root_cause: str
    difficulty: Difficulty
    diagnostic_steps: tuple[DiagnosticStep, ...]
    solution: str
    keywords: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Scenario Registry
# ---------------------------------------------------------------------------

_SCENARIOS: dict[str, Scenario] = {}


def register_scenario(scenario: Scenario) -> Scenario:
    """Register a scenario in the global registry."""
    _SCENARIOS[scenario.scenario_id] = scenario
    return scenario


def get_scenario(scenario_id: str) -> Scenario:
    """Retrieve a scenario by ID.

    Raises:
        KeyError: If the scenario ID is not registered.
    """
    return _SCENARIOS[scenario_id]


def list_scenarios() -> list[Scenario]:
    """Return all registered scenarios in ID order."""
    return [_SCENARIOS[k] for k in sorted(_SCENARIOS)]


# ---------------------------------------------------------------------------
# Built-in scenarios
# ---------------------------------------------------------------------------

NET_001 = register_scenario(
    Scenario(
        scenario_id="NET-001",
        title="Routing loop between three routers",
        description=(
            "Three routers (R1, R2, R3) form a triangle topology. After a recent "
            "redistribution change, traceroute from the branch office shows packets "
            "bouncing between R2 and R3 with TTL expiry. R1 has a static route to "
            "10.0.0.0/8 redistributed into OSPF without a route-map filter."
        ),
        root_cause="Redistributed static route without a route-map filter creates a feedback loop",
        difficulty=Difficulty.HARD,
        diagnostic_steps=(
            DiagnosticStep(
                command="show ip route 10.0.0.0",
                expected_output="O E2 10.0.0.0/8 [110/20] via 192.168.1.2",
                explanation="OSPF external route should not be present on the originating router",
            ),
            DiagnosticStep(
                command="show ip ospf database external",
                expected_output="Type-5 AS External Link States",
                explanation="External LSA confirms the redistributed route is flooding the domain",
            ),
            DiagnosticStep(
                command="show route-map",
                expected_output="(empty or missing filter)",
                explanation="Absence of route-map on redistribution is the root cause",
            ),
        ),
        solution=(
            "Apply a route-map with a prefix-list on the redistribute statement "
            "to filter the 10.0.0.0/8 static route from being re-learned via OSPF."
        ),
        keywords=("route-map", "redistribute", "filter", "loop", "prefix-list"),
    )
)

NET_002 = register_scenario(
    Scenario(
        scenario_id="NET-002",
        title="MTU black hole on IPsec tunnel",
        description=(
            "Users report that small pings succeed across the site-to-site VPN but "
            "large file transfers stall after the TCP handshake. The IPsec tunnel "
            "endpoints show no errors. A firewall between the sites drops ICMP "
            "type 3 code 4 (fragmentation needed) packets."
        ),
        root_cause="Path MTU discovery is blocked by a firewall dropping ICMP unreachable messages",
        difficulty=Difficulty.MEDIUM,
        diagnostic_steps=(
            DiagnosticStep(
                command="ping -s 1400 -M do 10.1.1.1",
                expected_output="(timeout, no response)",
                explanation="Large DF-set packets are silently dropped -- classic PMTUD black hole",
            ),
            DiagnosticStep(
                command="show crypto ipsec sa | include mtu",
                expected_output="path-mtu 1500",
                explanation="Tunnel MTU has not adjusted because ICMP frag-needed is blocked",
            ),
            DiagnosticStep(
                command="show access-list | include icmp",
                expected_output="deny icmp any any unreachable",
                explanation="Firewall ACL is blocking the ICMP messages needed for PMTUD",
            ),
        ),
        solution=(
            "Permit ICMP type 3 code 4 through the firewall, or configure TCP MSS "
            "clamping on the tunnel interface to avoid reliance on PMTUD."
        ),
        keywords=("mtu", "pmtud", "icmp", "fragmentation", "tcp-mss", "black-hole"),
    )
)

NET_003 = register_scenario(
    Scenario(
        scenario_id="NET-003",
        title="BGP peering flap every 90 seconds",
        description=(
            "An eBGP session between AS 65001 and AS 65002 establishes but drops "
            "exactly every 90 seconds. Both sides show 'hold timer expired' as the "
            "disconnect reason. One side uses default timers; the other has custom "
            "timers configured."
        ),
        root_cause="Mismatched BGP hold timers -- one side at 90s (custom), other at 180s (default)",
        difficulty=Difficulty.MEDIUM,
        diagnostic_steps=(
            DiagnosticStep(
                command="show bgp neighbors 192.168.100.1 | include timer",
                expected_output="Hold time is 90, keepalive interval is 30",
                explanation="Negotiated hold timer is 90s (minimum of both sides)",
            ),
            DiagnosticStep(
                command="show bgp neighbors 192.168.100.1 | include Hold",
                expected_output="Configured hold time is 90",
                explanation="One neighbor has a custom 90s hold timer configured",
            ),
            DiagnosticStep(
                command="debug bgp keepalives",
                expected_output="KEEPALIVE received too late",
                explanation="Keepalives from the default-timer side arrive outside the 90s window",
            ),
        ),
        solution=(
            "Align BGP timers on both peers. Either set matching hold/keepalive "
            "values or use BFD for fast failure detection with relaxed hold timers."
        ),
        keywords=("bgp", "hold-timer", "keepalive", "flap", "timer-mismatch"),
    )
)

NET_004 = register_scenario(
    Scenario(
        scenario_id="NET-004",
        title="DNS resolution fails for internal hosts",
        description=(
            "Internal clients can resolve public DNS names (e.g., google.com) but "
            "cannot resolve names in the corp.example.com zone. The internal DNS "
            "server is authoritative for example.com but the corp subdomain was "
            "recently delegated to a new server that is not yet reachable from "
            "the recursive resolver."
        ),
        root_cause="Split-horizon DNS with missing or unreachable zone delegation for corp.example.com",
        difficulty=Difficulty.EASY,
        diagnostic_steps=(
            DiagnosticStep(
                command="nslookup server1.corp.example.com",
                expected_output="** server can't find server1.corp.example.com: SERVFAIL",
                explanation="SERVFAIL indicates the resolver tried delegation but the target is unreachable",
            ),
            DiagnosticStep(
                command="dig NS corp.example.com",
                expected_output="ns1.corp.example.com. (NXDOMAIN or timeout on glue)",
                explanation="Delegation record exists but the delegated server is not reachable",
            ),
            DiagnosticStep(
                command="ping ns1.corp.example.com",
                expected_output="(timeout)",
                explanation="The delegated nameserver is unreachable, confirming the root cause",
            ),
        ),
        solution=(
            "Ensure the delegated nameserver (ns1.corp.example.com) is reachable "
            "from the recursive resolver. Verify firewall rules allow DNS (TCP/UDP 53) "
            "and add the correct glue records in the parent zone."
        ),
        keywords=("dns", "delegation", "split-horizon", "servfail", "zone", "glue"),
    )
)

NET_005 = register_scenario(
    Scenario(
        scenario_id="NET-005",
        title="OSPF neighbor stuck in EXSTART",
        description=(
            "Two OSPF routers on a shared Ethernet segment see each other in the "
            "neighbor table but the adjacency is stuck in EXSTART/EXCHANGE state. "
            "Both routers have area 0 configured on the interface. Debug shows "
            "repeated DBD packet retransmissions with sequence number mismatch."
        ),
        root_cause="MTU mismatch on the OSPF-enabled interfaces",
        difficulty=Difficulty.MEDIUM,
        diagnostic_steps=(
            DiagnosticStep(
                command="show ip ospf interface eth0",
                expected_output="MTU 1500",
                explanation="Check MTU on the local interface",
            ),
            DiagnosticStep(
                command="show ip ospf neighbor",
                expected_output="State: EXSTART/-",
                explanation="Neighbor stuck in EXSTART confirms DBD exchange failure",
            ),
            DiagnosticStep(
                command="debug ip ospf adj",
                expected_output="Rcv DBD from x.x.x.x : MTU mismatch",
                explanation="Debug explicitly shows MTU mismatch as the failure reason",
            ),
        ),
        solution=(
            "Set matching MTU values on both OSPF interfaces, or use "
            "'ip ospf mtu-ignore' as a temporary workaround (not recommended "
            "for production)."
        ),
        keywords=("ospf", "mtu", "exstart", "dbd", "adjacency", "mtu-ignore"),
    )
)

NET_006 = register_scenario(
    Scenario(
        scenario_id="NET-006",
        title="Intermittent ACL drops on return traffic",
        description=(
            "A server behind a stateless firewall can initiate outbound TCP "
            "connections, but inbound connections to its services are intermittently "
            "dropped. The ACL permits inbound traffic to the service port, but "
            "return traffic (outbound from server with ephemeral source port) "
            "is dropped because the ACL lacks an established/related rule."
        ),
        root_cause="Stateless ACL missing a rule to permit established/related return traffic",
        difficulty=Difficulty.HARD,
        diagnostic_steps=(
            DiagnosticStep(
                command="show access-list 101",
                expected_output="permit tcp any host 10.1.1.10 eq 443\ndeny ip any any log",
                explanation="ACL permits inbound to 443 but has no rule for return traffic",
            ),
            DiagnosticStep(
                command="show access-list 101 | include deny.*log",
                expected_output="deny ip any any log (1523 matches)",
                explanation="High match count on the implicit deny confirms traffic is being dropped",
            ),
            DiagnosticStep(
                command="show log | include ACL",
                expected_output="denied tcp 10.1.1.10(49152) -> 203.0.113.5(443)",
                explanation="Log shows return traffic from ephemeral port being denied",
            ),
        ),
        solution=(
            "Add a rule permitting established/related TCP traffic: "
            "'permit tcp host 10.1.1.10 any established' or migrate to a "
            "stateful firewall that tracks connection state automatically."
        ),
        keywords=("acl", "stateless", "established", "return-traffic", "ephemeral", "stateful"),
    )
)


# ---------------------------------------------------------------------------
# Scenario prompt formatter
# ---------------------------------------------------------------------------


def format_scenario_prompt(scenario: Scenario) -> str:
    """Format a scenario into a prompt string for the mock LLM.

    Returns a structured prompt describing the network problem and asking
    for a diagnosis and solution.
    """
    return (
        f"Network Troubleshooting Scenario: {scenario.title}\n"
        f"Scenario ID: {scenario.scenario_id}\n"
        f"Difficulty: {scenario.difficulty.value}\n\n"
        f"Problem Description:\n{scenario.description}\n\n"
        "Please provide:\n"
        "1. Your diagnosis of the root cause\n"
        "2. The diagnostic commands you would run and what you expect to see\n"
        "3. The recommended solution\n"
    )
