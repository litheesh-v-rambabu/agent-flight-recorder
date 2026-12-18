"""A deterministic benchmark of 120 tool-using tasks across 8 domains.

Each task carries the tool calls a correct agent should make, the (simulated) results those
tools return, and the facts a correct final answer must contain. Everything is generated
from a fixed seed so runs, labels and regression suites are reproducible.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

CITIES = ["Buffalo", "Austin", "Seattle", "Denver", "Boston", "Miami", "Chicago", "Phoenix", "Portland",
          "Atlanta", "San Diego", "Nashville", "Toronto", "London", "Tokyo", "Berlin"]
AIRPORTS = ["BUF", "AUS", "SEA", "DEN", "BOS", "MIA", "ORD", "PHX", "PDX", "ATL", "SAN", "BNA", "JFK", "SFO"]
AIRLINES = ["Delta", "United", "JetBlue", "Southwest", "Alaska", "American"]
CONDITIONS = ["sunny", "cloudy", "light rain", "snow showers", "thunderstorms", "fog", "windy"]
COMPANIES = [("Anthropic", "Dario Amodei", 2021), ("Stripe", "Patrick Collison", 2010),
             ("Figma", "Dylan Field", 2012), ("Databricks", "Ali Ghodsi", 2013), ("Notion", "Ivan Zhao", 2013),
             ("Airbnb", "Brian Chesky", 2008), ("Shopify", "Tobias Lutke", 2006), ("Canva", "Melanie Perkins", 2013),
             ("Duolingo", "Luis von Ahn", 2011), ("Discord", "Jason Citron", 2015)]
PEOPLE = ["Priya", "Marcus", "Elena", "Kenji", "Aisha", "Tom", "Sofia", "Omar", "Grace", "Diego"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
REPOS = ["payments-api", "web-frontend", "ml-pipeline", "auth-service", "search-indexer", "mobile-app"]
MONTHS = ["January", "February", "March", "April", "May", "June"]

TOOL_REGISTRY = {
    "geocode", "weather_api", "search_flights", "calculator", "sql_query", "web_search", "fetch_page",
    "check_calendar", "create_event", "run_tests", "lookup_order", "issue_refund",
}


@dataclass
class ToolStep:
    tool: str
    args: dict[str, Any]
    result: Any


@dataclass
class Task:
    task_id: str
    domain: str
    prompt: str
    steps: list[ToolStep]
    expected: str
    key_facts: list[str]
    difficulty: float
    answer_format: str = "text"  # text | json
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tools(self) -> list[str]:
        return [s.tool for s in self.steps]


def _weather(i: int, r: random.Random) -> Task:
    city, day = r.choice(CITIES), r.choice(DAYS)
    lat, lon = round(r.uniform(-60, 60), 2), round(r.uniform(-150, 150), 2)
    temp, cond = r.randint(12, 98), r.choice(CONDITIONS)
    return Task(
        f"weather-{i:03d}", "weather", f"What will the weather be in {city} on {day}?",
        [ToolStep("geocode", {"city": city}, {"lat": lat, "lon": lon}),
         ToolStep("weather_api", {"lat": lat, "lon": lon, "day": day}, {"temp_f": temp, "condition": cond})],
        f"{day} in {city}: {temp}°F and {cond}.", [str(temp), cond], r.uniform(0.1, 0.4))


def _flights(i: int, r: random.Random) -> Task:
    a, b = r.sample(AIRPORTS, 2)
    date = f"2027-0{r.randint(1, 9)}-{r.randint(10, 28)}"
    offers = sorted(({"airline": al, "price": r.randint(89, 640), "flight": f"{al[:2].upper()}{r.randint(100, 999)}"}
                     for al in r.sample(AIRLINES, 4)), key=lambda o: o["price"])
    best = offers[0]
    return Task(
        f"flights-{i:03d}", "flights", f"Find the cheapest flight from {a} to {b} on {date}.",
        [ToolStep("search_flights", {"origin": a, "dest": b, "date": date}, {"offers": offers})],
        f"Cheapest is {best['airline']} {best['flight']} at ${best['price']}.",
        [best["airline"], str(best["price"])], r.uniform(0.3, 0.7))


def _math(i: int, r: random.Random) -> Task:
    pct, base = r.choice([7, 12, 15, 18, 22, 35]), r.randint(120, 9800)
    val = round(pct * base / 100, 2)
    return Task(
        f"finance-{i:03d}", "finance", f"What is a {pct}% tip on a ${base} bill?",
        [ToolStep("calculator", {"expression": f"{pct}/100*{base}"}, {"value": val})],
        f"A {pct}% tip on ${base} is ${val}.", [f"{val}"], r.uniform(0.05, 0.3))


def _sql(i: int, r: random.Random) -> Task:
    cid, month, n = r.randint(1000, 9999), r.choice(MONTHS), r.randint(0, 42)
    return Task(
        f"sql-{i:03d}", "database", f"How many orders did customer {cid} place in {month}? Reply as JSON.",
        [ToolStep("sql_query", {"sql": f"SELECT COUNT(*) FROM orders WHERE customer_id={cid} AND month='{month}'"},
                  {"rows": [[n]]})],
        f'{{"customer_id": {cid}, "month": "{month}", "orders": {n}}}', [str(n)], r.uniform(0.3, 0.8),
        answer_format="json")


def _research(i: int, r: random.Random) -> Task:
    company, founder, year = r.choice(COMPANIES)
    return Task(
        f"research-{i:03d}", "research", f"Who founded {company} and in what year?",
        [ToolStep("web_search", {"query": f"{company} founder"}, {"results": [f"https://example.org/{company.lower()}"]}),
         ToolStep("fetch_page", {"url": f"https://example.org/{company.lower()}"},
                  {"text": f"{company} was founded in {year} by {founder} and others."})],
        f"{company} was founded by {founder} in {year}.", [founder.split()[-1], str(year)], r.uniform(0.4, 0.9))


def _calendar(i: int, r: random.Random) -> Task:
    person, day, hour = r.choice(PEOPLE), r.choice(DAYS), r.choice([9, 10, 11, 13, 14, 15, 16])
    free = r.random() > 0.25
    slot = hour if free else hour + 1
    return Task(
        f"calendar-{i:03d}", "calendar", f"Schedule a 30 minute sync with {person} on {day} at {hour}:00.",
        [ToolStep("check_calendar", {"person": person, "day": day}, {"free_at": [slot, slot + 2]}),
         ToolStep("create_event", {"person": person, "day": day, "hour": slot}, {"event_id": f"evt_{r.randint(1000, 9999)}"})],
        f"Booked with {person} on {day} at {slot}:00.", [person, f"{slot}:00"], r.uniform(0.4, 0.8),
        meta={"rescheduled": not free})


def _code(i: int, r: random.Random) -> Task:
    repo, failing, total = r.choice(REPOS), r.randint(0, 9), r.randint(80, 900)
    return Task(
        f"code-{i:03d}", "code", f"Run the test suite for {repo} and tell me how many tests fail.",
        [ToolStep("run_tests", {"repo": repo}, {"total": total, "failed": failing})],
        f"{repo}: {failing} of {total} tests fail.", [str(failing), str(total)], r.uniform(0.3, 0.7))


def _support(i: int, r: random.Random) -> Task:
    order, amount = f"A{r.randint(10000, 99999)}", round(r.uniform(9, 480), 2)
    return Task(
        f"support-{i:03d}", "support", f"Customer wants a refund for order {order}. Process it.",
        [ToolStep("lookup_order", {"order_id": order}, {"amount": amount, "status": "delivered"}),
         ToolStep("issue_refund", {"order_id": order, "amount": amount}, {"refund_id": f"rf_{r.randint(1000, 9999)}"})],
        f"Refunded ${amount} for order {order}.", [order, f"{amount}"], r.uniform(0.5, 0.95))


BUILDERS = [_weather, _flights, _math, _sql, _research, _calendar, _code, _support]


def build_tasks(n: int = 120, seed: int = 7) -> list[Task]:
    r = random.Random(seed)
    return [BUILDERS[i % len(BUILDERS)](i, r) for i in range(n)]


def task_index(tasks: list[Task]) -> dict[str, Task]:
    return {t.task_id: t for t in tasks}
