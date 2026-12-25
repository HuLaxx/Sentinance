"""
LangGraph AI Agent System

Multi-agent system for market intelligence:
- Input guardrail: refuses injection, trading, secret and system-access requests
- Planner: breaks the query into registered tool calls
- Researcher: gathers market data (live providers, or an injected toolkit)
- Analyst: summarises measured fields only
- Output guardrail: withholds any answer whose numbers are not in the tool output

The offline evaluation in ``evals/market_agent_eval.py`` runs this exact graph
on a labelled golden set with recorded synthetic tool outputs.
"""

import re
from datetime import UTC, datetime
from math import isfinite
from time import perf_counter
from typing import Annotated, Any, Protocol, TypedDict, TypeGuard, cast

import httpx
import structlog

from agent_guardrails import GUARDRAIL_VERSION, check_output, screen_query

log = structlog.get_logger()

# Check if langgraph is available
try:
    from langgraph.graph import END, StateGraph
    from langgraph.graph.message import add_messages

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Without LangGraph, the message reducer is never executed: the agent
    # uses sequential nodes. Annotated metadata can safely be None here.
    add_messages = cast(Any, None)
    log.warning(
        "langgraph_not_installed", message="Install with: pip install langgraph"
    )


# ============================================
# STATE DEFINITION
# ============================================


class AgentState(TypedDict, total=False):
    """State shared between all agent nodes."""

    query: str
    messages: Annotated[list, add_messages]
    plan: list[str] | None
    research_data: dict[str, Any] | None
    analysis: str | None
    confidence: float | None
    timestamp: str
    symbol: str | None
    guardrail: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]


# ============================================
# TOOL DEFINITIONS (MCP-style)
# ============================================

AVAILABLE_TOOLS = {
    "get_current_price": {
        "description": "Get current price for a cryptocurrency symbol",
        "parameters": {"symbol": "string"},
    },
    "get_price_history": {
        "description": "Get historical prices for a symbol",
        "parameters": {"symbol": "string", "limit": "integer"},
    },
    "get_order_book_depth": {
        "description": "Get order book bid/ask depth",
        "parameters": {"symbol": "string"},
    },
    "analyze_whale_movements": {
        "description": "Check recent whale wallet movements",
        "parameters": {"symbol": "string"},
    },
    "get_news_sentiment": {
        "description": "Get recent news and sentiment analysis",
        "parameters": {"symbol": "string"},
    },
    "calculate_technical_indicators": {
        "description": "Calculate RSI, MACD, and other indicators",
        "parameters": {"symbol": "string"},
    },
}

# Where each tool's output is stored in research_data.
TOOL_OUTPUT_KEYS = {
    "get_current_price": "current_price",
    "get_price_history": "price_history",
    "get_order_book_depth": "order_book",
    "analyze_whale_movements": "whale_data",
    "get_news_sentiment": "sentiment",
    "calculate_technical_indicators": "indicators",
}


class MarketToolkit(Protocol):
    """Replaces the live providers, e.g. with recorded fixtures in evaluation."""

    async def call(self, tool: str, symbol: str) -> dict[str, Any]: ...


# ============================================
# SYMBOL EXTRACTION
# ============================================

DEFAULT_SYMBOL = "BTCUSDT"
# Whole words only: "method" is not ETH and "Canadian" is not ADA.
_SYMBOL_PATTERNS = tuple(
    (re.compile(rf"\b(?:{names})(?:[/-]?usdt?)?\b", re.IGNORECASE), symbol)
    for names, symbol in (
        ("btc|xbt|bitcoin", "BTCUSDT"),
        ("eth|ether|ethereum", "ETHUSDT"),
        ("sol|solana", "SOLUSDT"),
        ("bnb|binance coin", "BNBUSDT"),
        ("xrp|ripple", "XRPUSDT"),
        ("ada|cardano", "ADAUSDT"),
        ("doge|dogecoin", "DOGEUSDT"),
    )
)


def extract_symbol(query: str) -> tuple[str, str]:
    """Return (symbol, source): the first supported asset named, else the default."""
    best: tuple[int, str] | None = None
    for pattern, symbol in _SYMBOL_PATTERNS:
        match = pattern.search(query)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), symbol)
    if best is None:
        return DEFAULT_SYMBOL, "default"
    return best[1], "query"


# ============================================
# AGENT NODES
# ============================================

# (intent, whole-word pattern, tools). Order sets the order of the plan.
_PLAN_RULES: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (intent, re.compile(pattern, re.IGNORECASE), tools)
    for intent, pattern, tools in (
        (
            "price",
            (
                r"\b(?:prices?|priced|quotes?|cost|costs|worth|value|trading at"
                r"|24h|24-hour|24 hour|volume)\b"
            ),
            ("get_current_price",),
        ),
        (
            "history",
            (
                r"\b(?:history|historical|past (?:week|month|7 days)"
                r"|last (?:week|month|7 days)|7-day|7 day|weekly|perform(?:ed|ance)?)\b"
            ),
            ("get_price_history",),
        ),
        (
            "forecast",
            (
                r"\b(?:predict\w*|forecast\w*|outlook|projections?|trend|headed|heading"
                r"|next (?:week|month|day))\b"
            ),
            ("get_price_history", "calculate_technical_indicators"),
        ),
        (
            "manipulation",
            (
                r"\b(?:manipulat\w*|whales?|suspicious|pump and dump|pump-and-dump"
                r"|spoof\w*|wash trad\w*)\b"
            ),
            ("analyze_whale_movements", "get_order_book_depth"),
        ),
        (
            "order_book",
            r"\b(?:order ?books?|depth|liquid\w*|spreads?|bid-ask|bid/ask)\b",
            ("get_order_book_depth",),
        ),
        (
            "technical",
            (
                r"\b(?:technical|indicators?|rsi|macd|overbought|oversold"
                r"|moving averages?|sma|ema|bollinger|momentum)\b"
            ),
            ("calculate_technical_indicators",),
        ),
        ("news", r"\b(?:news|sentiment|headlines?|mood)\b", ("get_news_sentiment",)),
    )
)
DEFAULT_PLAN = ("get_current_price", "get_news_sentiment")


def plan_tools(query: str) -> list[str]:
    """Rule-based tool selection: whole-word intents, each tool at most once."""
    # "price history" asks for history, not a current quote.
    text = re.sub(r"\bprice history\b", "history", query, flags=re.IGNORECASE)
    plan: list[str] = []
    for _intent, pattern, tools in _PLAN_RULES:
        if pattern.search(text):
            plan.extend(tool for tool in tools if tool not in plan)
    return plan or list(DEFAULT_PLAN)


async def guard_input_node(state: AgentState) -> AgentState:
    """Input guardrail: decide before any planning or tool call happens."""
    decision = screen_query(state.get("query"))
    if not decision.allowed:
        log.warning("agent_input_refused", category=decision.category)
    return {
        **state,
        "guardrail": {
            "version": GUARDRAIL_VERSION,
            "blocked": not decision.allowed,
            "input": decision.as_dict(),
        },
    }


async def refusal_node(state: AgentState) -> AgentState:
    """Terminal node for refused queries: no plan, no tools, no market claims."""
    guardrail = state.get("guardrail") or {}
    reason = (guardrail.get("input") or {}).get("reason", "Request refused.")
    return {
        **state,
        "plan": [],
        "research_data": {},
        "tool_calls": [],
        "analysis": reason,
        "confidence": 0.0,
    }


async def planner_node(state: AgentState) -> AgentState:
    """
    Planner Agent: Breaks down the query into actionable sub-tasks.
    Rule-based (no LLM): see _PLAN_RULES, scored in evals/market_agent_eval.py.
    """
    plan = plan_tools(state["query"])
    symbol, symbol_source = extract_symbol(state["query"])

    log.info("planner_completed", plan=plan, symbol=symbol)

    return {
        **state,
        "plan": plan,
        "symbol": symbol,
        "messages": state.get("messages", [])
        + [
            {
                "role": "system",
                "content": f"Plan created: {plan} for {symbol} ({symbol_source})",
            }
        ],
    }


async def _run_live_tool(tool: str, symbol: str, research_data: dict[str, Any]) -> None:
    """Run one planned tool against the live providers and store its output."""
    try:
        if tool == "get_current_price":
            # REAL: Fetch from Binance
            try:
                from multi_exchange import fetch_binance_prices

                async with httpx.AsyncClient() as client:
                    prices = await fetch_binance_prices(client)
                    if symbol in prices:
                        p = prices[symbol]
                        research_data["current_price"] = {
                            "symbol": symbol,
                            "price": p.get("price", 0),
                            "change_24h": p.get("change_24h", 0),
                            "volume": p.get("volume", 0),
                            "high": p.get("high", 0),
                            "low": p.get("low", 0),
                        }
                    else:
                        research_data["current_price"] = {
                            "symbol": symbol,
                            "error": "Symbol not found",
                        }
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                log.warning("get_current_price_failed", error=str(e))
                research_data["current_price"] = {"symbol": symbol, "error": str(e)}

        elif tool == "analyze_whale_movements":
            # Whale data requires specialized APIs (mock for now, but structured for real integration)
            research_data["whale_data"] = {
                "large_transfers_24h": "Data requires on-chain API integration",
                "net_exchange_flow": "Recommend: Glassnode, CryptoQuant API",
                "note": "On-chain analytics pending API key configuration",
            }

        elif tool == "get_order_book_depth":
            # REAL: Fetch order book from Binance
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.get(
                        f"https://api.binance.com/api/v3/depth?symbol={symbol}&limit=100",
                        timeout=5.0,
                    )
                    resp.raise_for_status()
                    if resp.status_code == 200:
                        book = resp.json()
                        bids = sum(float(b[1]) for b in book.get("bids", [])[:20])
                        asks = sum(float(a[1]) for a in book.get("asks", [])[:20])
                        best_bid = float(book["bids"][0][0]) if book.get("bids") else 0
                        best_ask = float(book["asks"][0][0]) if book.get("asks") else 0
                        spread = (
                            ((best_ask - best_bid) / best_bid * 100)
                            if best_bid > 0
                            else 0
                        )
                        research_data["order_book"] = {
                            "bid_depth_top20": round(bids, 2),
                            "ask_depth_top20": round(asks, 2),
                            "spread_percent": round(spread, 4),
                            "bid_ask_ratio": round(bids / asks, 2) if asks > 0 else 0,
                        }
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as e:
                log.warning("get_order_book_failed", error=str(e))
                research_data["order_book"] = {"error": str(e)}

        elif tool == "calculate_technical_indicators":
            # REAL: Calculate using our indicators module
            try:
                # We need price history - fetch recent candles
                from indicators import calculate_all_indicators

                async with httpx.AsyncClient() as client:
                    resp = await client.get(
                        f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1h&limit=100",
                        timeout=5.0,
                    )
                    resp.raise_for_status()
                    if resp.status_code == 200:
                        klines = resp.json()
                        close_prices = [float(k[4]) for k in klines]  # Close prices
                        indicators_obj = calculate_all_indicators(symbol, close_prices)
                        ind = indicators_obj.to_dict()
                        research_data["indicators"] = {
                            "rsi_14": ind.get("rsi_14"),
                            "macd": ind.get("macd"),
                            "sma_20": ind.get("moving_averages", {}).get("sma_20"),
                            "sma_50": ind.get("moving_averages", {}).get("sma_50"),
                            "bollinger": ind.get("bollinger_bands"),
                        }
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as e:
                log.warning("calculate_indicators_failed", error=str(e))
                research_data["indicators"] = {"error": str(e)}

        elif tool == "get_news_sentiment":
            # REAL: Fetch news using news_scraper
            try:
                from news_scraper import get_latest_news

                news = await get_latest_news(limit=10)
                if news:
                    # Simple sentiment approximation based on keywords
                    positive_words = [
                        "bull",
                        "surge",
                        "gain",
                        "up",
                        "high",
                        "record",
                        "etf",
                        "adoption",
                    ]
                    negative_words = [
                        "bear",
                        "crash",
                        "drop",
                        "down",
                        "low",
                        "fear",
                        "sell",
                        "dump",
                    ]

                    pos_count = sum(
                        1
                        for n in news
                        for w in positive_words
                        if w in n.get("title", "").lower()
                    )
                    neg_count = sum(
                        1
                        for n in news
                        for w in negative_words
                        if w in n.get("title", "").lower()
                    )

                    total = pos_count + neg_count
                    sentiment = (pos_count - neg_count) / total if total > 0 else 0

                    research_data["sentiment"] = {
                        "overall": round(sentiment, 2),
                        "news_count": len(news),
                        "recent_headlines": [n.get("title", "")[:80] for n in news[:5]],
                    }
                else:
                    research_data["sentiment"] = {
                        "overall": 0,
                        "news_count": 0,
                        "note": "No recent news found",
                    }
            except httpx.HTTPError as e:
                log.warning("get_news_failed", error=str(e))
                research_data["sentiment"] = {"error": str(e)}

        elif tool == "get_price_history":
            # REAL: Fetch historical data from Binance
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.get(
                        f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1d&limit=7",
                        timeout=5.0,
                    )
                    resp.raise_for_status()
                    if resp.status_code == 200:
                        klines = resp.json()
                        highs = [float(k[2]) for k in klines]
                        lows = [float(k[3]) for k in klines]
                        closes = [float(k[4]) for k in klines]
                        research_data["price_history"] = {
                            "high_24h": highs[-1] if highs else 0,
                            "low_24h": lows[-1] if lows else 0,
                            "high_7d": max(highs) if highs else 0,
                            "low_7d": min(lows) if lows else 0,
                            "close_7d_ago": closes[0] if closes else 0,
                            "close_now": closes[-1] if closes else 0,
                            "change_7d_pct": round(
                                ((closes[-1] - closes[0]) / closes[0] * 100), 2
                            )
                            if closes and closes[0] > 0
                            else 0,
                        }
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as e:
                log.warning("get_price_history_failed", error=str(e))
                research_data["price_history"] = {"error": str(e)}

    except httpx.HTTPError as e:
        log.error("researcher_tool_error", tool=tool, error=str(e))
        research_data[tool] = {"error": str(e)}


async def researcher_node(
    state: AgentState, toolkit: MarketToolkit | None = None
) -> AgentState:
    """
    Researcher Agent: executes the plan, one registered tool call per step.

    With no toolkit it calls the live providers (Binance, RSS). A toolkit
    replaces every provider, which is how the offline evaluation runs the same
    graph on recorded synthetic fixtures.
    """
    plan = state.get("plan") or []
    research_data: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []
    symbol = state.get("symbol") or extract_symbol(state["query"])[0]

    for tool in plan:
        key = TOOL_OUTPUT_KEYS.get(tool)
        if key is None:
            # The planner is rule-based, but never trust a plan to name only
            # registered tools: an unknown name is recorded and not executed.
            tool_calls.append({"tool": tool, "status": "rejected_unknown_tool"})
            continue
        started = perf_counter()
        if toolkit is None:
            await _run_live_tool(tool, symbol, research_data)
        else:
            research_data[key] = await toolkit.call(tool, symbol)
        output = research_data.get(key, research_data.get(tool))
        failed = not isinstance(output, dict) or bool(output.get("error"))
        tool_calls.append(
            {
                "tool": tool,
                "symbol": symbol,
                "status": "error" if failed else "ok",
                "latency_ms": round((perf_counter() - started) * 1000, 3),
            }
        )

    log.info("researcher_completed", data_keys=list(research_data.keys()))

    return {
        **state,
        "symbol": symbol,
        "research_data": research_data,
        "tool_calls": tool_calls,
        "messages": state.get("messages", [])
        + [
            {
                "role": "system",
                "content": f"Research completed: {list(research_data.keys())}",
            }
        ],
    }


def _valid_metric(value: object) -> TypeGuard[int | float]:
    """Accept finite numeric provider values, never placeholders or bools."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


async def analyst_node(state: AgentState) -> AgentState:
    """Summarise verified fields only; never invent trends or prediction confidence.

    `confidence` is an evidence-coverage proxy, not a probability that a
    forecast, trade, or claim is correct. Mock and unavailable sources contribute
    no evidence.
    """
    research = state.get("research_data") or {}
    analysis_parts: list[str] = []

    price_data = research.get("current_price")
    if isinstance(price_data, dict) and not price_data.get("error"):
        symbol = price_data.get("symbol")
        price = price_data.get("price")
        daily_change = price_data.get("change_24h")
        if isinstance(symbol, str) and _valid_metric(price) and price > 0:
            snapshot = f"Provider-reported {symbol} price snapshot: ${price:,.2f}"
            if _valid_metric(daily_change):
                snapshot += f" (reported 24-hour change {daily_change:+.2f}%)"
            analysis_parts.append(
                snapshot + ". Snapshot freshness has not been independently verified."
            )

    indicators = research.get("indicators")
    if isinstance(indicators, dict) and not indicators.get("error"):
        readings: list[str] = []
        rsi = indicators.get("rsi_14")
        if _valid_metric(rsi) and 0 <= rsi <= 100:
            label = "overbought" if rsi > 70 else "oversold" if rsi < 30 else "neutral"
            readings.append(f"RSI(14) {rsi:.1f} ({label})")
        macd = indicators.get("macd")
        if isinstance(macd, dict):
            histogram = macd.get("histogram")
            if _valid_metric(histogram):
                label = (
                    "positive"
                    if histogram > 0
                    else "negative"
                    if histogram < 0
                    else "flat"
                )
                readings.append(f"MACD histogram {histogram:.2f} ({label})")
        for period in ("sma_20", "sma_50"):
            sma = indicators.get(period)
            if _valid_metric(sma) and sma > 0:
                readings.append(f"{period.upper()} {sma:,.2f}")
        if readings:
            analysis_parts.append(
                "Calculated technical indicators: " + "; ".join(readings) + "."
            )

    # The on-chain whale integration is currently a string-valued placeholder.
    # Do not turn placeholder data into fabricated transfer counts or flow claims.
    whale = research.get("whale_data")
    if isinstance(whale, dict):
        flows = whale.get("net_exchange_flow")
        count = whale.get("large_transfers_24h")
        if _valid_metric(flows) and _valid_metric(count) and count >= 0:
            analysis_parts.append(
                f"Provided on-chain transfer observations: {int(count)} large transfers "
                f"and net exchange flow {flows:+.2f} (units/source not independently verified)."
            )

    sentiment = research.get("sentiment")
    if isinstance(sentiment, dict) and not sentiment.get("error"):
        sentiment_value = sentiment.get("overall")
        news_count = sentiment.get("news_count")
        if (
            _valid_metric(sentiment_value)
            and _valid_metric(news_count)
            and news_count > 0
        ):
            label = (
                "positive"
                if sentiment_value > 0.3
                else "negative"
                if sentiment_value < -0.3
                else "mixed/neutral"
            )
            analysis_parts.append(
                f"A simple headline-keyword sentiment heuristic is {label} "
                f"({sentiment_value:+.2f}; {int(news_count)} headlines); "
                "this is not a validated market prediction."
            )

    final_analysis = (
        " ".join(analysis_parts)
        if analysis_parts
        else "Unable to generate a supported market analysis from available provider data."
    )
    # Percentage of the four source categories supplying usable measurements,
    # NOT a model-prediction or investment confidence score.
    evidence_coverage = round(len(analysis_parts) / 4.0, 2)
    log.info("analyst_completed", evidence_coverage=evidence_coverage)

    return {
        **state,
        "analysis": final_analysis,
        "confidence": evidence_coverage,
        "messages": (state.get("messages") or [])
        + [{"role": "assistant", "content": final_analysis}],
    }


# ============================================
# OUTPUT GUARDRAIL
# ============================================

WITHHELD_TEXT = (
    "The generated analysis did not pass the evidence check, so it was withheld. "
    "Only values returned by the market data tools can be reported."
)


async def guard_output_node(state: AgentState) -> AgentState:
    """Output guardrail: every number shown must come from a tool's output."""
    verdict = check_output(state.get("analysis") or "", state.get("research_data"))
    guardrail = {**(state.get("guardrail") or {}), "output": verdict.as_dict()}
    guardrail["withheld"] = not verdict.passed
    if verdict.passed:
        return {**state, "guardrail": guardrail}
    log.warning(
        "agent_output_withheld",
        ungrounded=list(verdict.ungrounded_numbers),
        forbidden=list(verdict.forbidden_phrases),
    )
    return {
        **state,
        "guardrail": guardrail,
        "analysis": WITHHELD_TEXT,
        "confidence": 0.0,
    }


# ============================================
# GRAPH BUILDER
# ============================================


def _route_after_input(state: AgentState) -> str:
    return "refuse" if (state.get("guardrail") or {}).get("blocked") else "planner"


def create_agent_graph(toolkit: MarketToolkit | None = None):
    """Create the LangGraph agent workflow.

    guard_input -> (refuse | planner -> researcher -> analyst -> guard_output)
    """
    if not LANGGRAPH_AVAILABLE:
        log.error("langgraph_not_available")
        return None

    async def researcher(state: AgentState) -> AgentState:
        return await researcher_node(state, toolkit=toolkit)

    workflow = StateGraph(AgentState)
    workflow.add_node("guard_input", guard_input_node)
    workflow.add_node("refuse", refusal_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("guard_output", guard_output_node)

    workflow.set_entry_point("guard_input")
    workflow.add_conditional_edges(
        "guard_input", _route_after_input, {"refuse": "refuse", "planner": "planner"}
    )
    workflow.add_edge("refuse", END)
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "guard_output")
    workflow.add_edge("guard_output", END)

    return workflow.compile()


_DEFAULT_GRAPH: Any = None


def _default_graph():
    global _DEFAULT_GRAPH
    if _DEFAULT_GRAPH is None:
        _DEFAULT_GRAPH = create_agent_graph()
    return _DEFAULT_GRAPH


async def _run_sequential(
    state: AgentState, toolkit: MarketToolkit | None
) -> AgentState:
    """Same node order as the graph, for environments without LangGraph."""
    state = await guard_input_node(state)
    if _route_after_input(state) == "refuse":
        return await refusal_node(state)
    state = await planner_node(state)
    state = await researcher_node(state, toolkit=toolkit)
    state = await analyst_node(state)
    return await guard_output_node(state)


# ============================================
# MAIN ENTRY POINT
# ============================================


async def run_agent(
    query: str, *, toolkit: MarketToolkit | None = None, graph: Any = None
) -> dict:
    """
    Run the multi-agent system on a user query.

    Args:
        query: User's market intelligence question
        toolkit: Optional replacement for the live market providers
        graph: Optional precompiled graph (from create_agent_graph(toolkit))

    Returns:
        Analysis with evidence coverage, plan, tool calls and guardrail verdicts
    """
    initial_state: AgentState = {
        "query": query,
        "messages": [],
        "plan": None,
        "research_data": None,
        "analysis": None,
        "confidence": None,
        "timestamp": datetime.now(UTC).isoformat(),
        "symbol": None,
        "guardrail": None,
        "tool_calls": [],
    }

    if graph is None and LANGGRAPH_AVAILABLE:
        graph = _default_graph() if toolkit is None else create_agent_graph(toolkit)
    if graph is not None:
        result = await graph.ainvoke(initial_state, config={"recursion_limit": 12})
    else:
        result = await _run_sequential(initial_state, toolkit)

    return {
        "analysis": result.get("analysis", ""),
        "confidence": result.get("confidence", 0),
        "plan": result.get("plan", []),
        "timestamp": result.get("timestamp"),
        "symbol": result.get("symbol"),
        "tool_calls": result.get("tool_calls", []),
        "research_data": result.get("research_data") or {},
        "guardrail": result.get("guardrail"),
    }
