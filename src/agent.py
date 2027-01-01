"""An AI investigator: it picks tools, reads the results, then writes a checked report."""
import os
import time

import httpx

from src.check import VERDICTS, problems
from src.tools import Case

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_STEPS = 15

RULES = """You investigate payments that a fraud model flagged as possible money laundering.
The model is often wrong, so do not assume the payment is suspicious.

Use the tools to gather evidence, and look for innocent explanations as well as bad signs.
One clue is never enough. When you have checked enough, call submit_report.

Rules for the report:
- suspicious: several separate clues point to laundering.
- looks_normal: the evidence fits ordinary behaviour.
- not_enough_evidence: the evidence is thin or mixed. Choose this rather than guess.
- Each claim is one short sentence, with the ids of the payments that support it.
- Use only facts returned by the tools, and copy figures exactly.
- If a tool found nothing, cite the flagged payment's own id for that claim.
- You advise a human, who makes the final decision."""


def _tool(name, description, **fields):
    tool = {"name": name, "description": description}
    if fields:
        tool["parameters"] = {
            "type": "OBJECT", "required": [f for f in fields if f != "hours"],
            "properties": {field: {"type": kind} for field, kind in fields.items()},
        }
    return tool


TOOLS = [
    _tool("pair_history", "Earlier payments between two accounts, in both directions.",
          sender="STRING", receiver="STRING"),
    _tool("account_profile", "Typical and largest amounts an account has sent and received.",
          account="STRING"),
    _tool("recent_activity", "Latest money in and out of an account. hours defaults to 48.",
          account="STRING", hours="INTEGER"),
    _tool("connections", "How many different accounts an account pays and is paid by.",
          account="STRING"),
    _tool("find_circle", "Whether money went from the receiver back to the sender earlier."),
    {
        "name": "submit_report",
        "description": "Finish the investigation.",
        "parameters": {
            "type": "OBJECT",
            "required": ["verdict", "summary", "claims"],
            "properties": {
                "verdict": {"type": "STRING", "enum": list(VERDICTS)},
                "summary": {"type": "STRING"},
                "claims": {"type": "ARRAY", "items": {
                    "type": "OBJECT",
                    "required": ["text", "payment_ids"],
                    "properties": {
                        "text": {"type": "STRING"},
                        "payment_ids": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    },
                }},
            },
        },
    },
]
TOOL_NAMES = {tool["name"] for tool in TOOLS} - {"submit_report"}


class AgentError(Exception):
    """The investigation could not be finished."""


class ServiceError(AgentError):
    """Gemini itself is unavailable, so the agent isn't to blame."""


def send(name: str, url: str, headers: dict, body: dict, client=None, wait=time.sleep,
         timeout: int = 120, hint: str = "Check your internet connection.") -> dict:
    """Post a request, waiting and retrying when the service is busy."""
    post = (client or httpx).post
    for delay in (5, 20, 60, None):
        try:
            response = post(url, headers=headers, json=body, timeout=timeout)
        except httpx.HTTPError as error:
            raise ServiceError(f"Could not reach {name}. {hint}") from error
        if response.status_code not in (429, 503, 529) or delay is None:
            break
        print(f"  {name} is busy or at its limit. Trying again in {delay} seconds...")
        wait(delay)
    if response.status_code != 200:
        try:
            error = response.json()["error"]
            reason = error if isinstance(error, str) else error["message"]
        except (ValueError, KeyError, TypeError):
            reason = "no details given"
        raise ServiceError(f"{name} returned an error ({response.status_code}): {reason}")
    return response.json()


def ask_gemini(messages: list, client: httpx.Client | None = None, wait=time.sleep,
               usage: dict | None = None) -> dict:
    """Send the conversation and return Gemini's next message. Records tokens and model used."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ServiceError("GEMINI_API_KEY is missing. Add it to your .env file.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    reply = send("Gemini", URL.format(model=model), {"x-goog-api-key": key}, {
        "systemInstruction": {"parts": [{"text": RULES}]},
        "contents": messages,
        "tools": [{"functionDeclarations": TOOLS}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        "generationConfig": {"temperature": 0},
    }, client, wait)
    if usage is not None:
        # The model that really answered, which can differ from the one we asked for.
        usage["model"] = reply.get("modelVersion", model)
        usage["tokens"] = (usage.get("tokens", 0)
                           + reply.get("usageMetadata", {}).get("totalTokenCount", 0))
    try:
        message = reply["candidates"][0]["content"]
        message["parts"]
    except (KeyError, IndexError, TypeError) as error:
        raise AgentError("Gemini sent an empty reply. Please try again.") from error
    return message


def investigate(case: Case, ask=ask_gemini, log=print) -> dict:
    """Run one investigation and return a report whose evidence has been checked."""
    evidence = [case.payment]
    used, rejected = [], 0
    messages = [{"role": "user", "parts": [{"text": f"Flagged payment: {case.payment}"}]}]

    for _ in range(MAX_STEPS):
        message = ask(messages)
        # Sent back unchanged: Gemini attaches signatures it needs on the next turn.
        messages.append(message)
        calls = [part["functionCall"] for part in message["parts"] if "functionCall" in part]
        if not calls:
            messages.append({"role": "user", "parts": [{"text": "Use a tool or submit_report."}]})
            continue

        replies = []
        for call in calls:
            name, inputs = call.get("name"), call.get("args") or {}
            if name == "submit_report":
                wrong = problems(inputs, evidence)
                if not wrong:
                    return {"payment": case.payment, "verdict": inputs["verdict"],
                            "summary": inputs.get("summary", ""), "claims": inputs["claims"],
                            "tools_used": used, "rejected_reports": rejected}
                rejected += 1
                log(f"  Report rejected: {'; '.join(wrong)}")
                output = {"rejected": wrong}
            elif name in TOOL_NAMES:
                log(f"  {name}({', '.join(map(str, inputs.values()))})")
                try:
                    output = getattr(case, name)(**inputs)
                    evidence.append(output)
                    used.append(name)
                except (TypeError, ValueError) as error:
                    output = {"error": f"Wrong inputs: {error}"}
            else:
                output = {"error": f"There is no tool called {name}."}
            reply = {"name": name, "response": output}
            if "id" in call:
                reply["id"] = call["id"]
            replies.append({"functionResponse": reply})
        messages.append({"role": "user", "parts": replies})

    raise AgentError(f"No acceptable report after {MAX_STEPS} steps.")
