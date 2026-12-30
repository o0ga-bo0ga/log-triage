# Log Triage

Give it the logs of several services during an incident, and it writes a triage report: what is wrong, how severe it
is, which service probably caused it, and what to check next. It only advises. It never takes actions.

The hard part is that the loudest service is often not the broken one. A database that logs three quiet warnings can
make five other services scream. This project is about finding the quiet one, and about measuring how often that works.

Built with [CrewAI](https://github.com/crewAIInc/crewAI) and Gemini as a project for learning to build, test and watch
AI agents. All logs are synthetic.

## How it works

```mermaid
flowchart TD
    log[Log file] --> parse["Parse the log, measure severity"]
    parse --> digest["Digest: shorten thousands of lines<br/>to one summary per service"]
    digest --> junior(["Classifier (junior)<br/>names the root cause"])
    junior --> sure{"Confidence<br/>above 0.9?"}
    sure -- yes --> fix(["Fix suggestor<br/>explains what happened, lists next steps"])
    sure -- "no, or no valid answer" --> senior(["Senior engineer<br/>searches the full log"])
    senior --> settle["Compare the two answers"]
    settle --> fix
    fix --> report[Triage report]
```

Rounded boxes are LLM agents. Everything else is plain Python. If neither the junior nor the senior gives a valid
answer, there is no report, only the reason.

- **Code does what code can do.** Parsing, severity, comparing the two answers and the report's warnings need no LLM.
- **Every claim points at log lines.** Code checks that the cited lines exist and belong to the right service. An answer
  that fails is sent back with the reason.
- **The senior is not told the junior's answer,** because it would tend to agree. It gets a list of suspects in
  alphabetical order and two read-only search tools, with at most 6 lookups per attempt.
- **When the two disagree, the report says so.** The senior's answer is used but marked "tentative", and a tentative
  report only suggests things to investigate, not fixes.

## Example

From a real run on `gemini-3.1-flash-lite`. The log has a harmless disk warning on `message-queue` about two minutes before
the real fault, a lock problem in `main-db`. The junior fell for it and the senior did not. (This run was forced to use
the senior, to show that path.) Shortened:

```json
{
  "incident": {
    "status": "tentative",
    "category": "db_slowdown",
    "root_cause_candidates": [
      { "service": "main-db", "evidence_lines": [1761, 1765, 1819], "symptom_lines": [1776] }
    ],
    "limitations": "Two reviews disagree: the first one blamed message-queue."
  },
  "severity": "medium",
  "plan": {
    "next_steps": [
      {
        "kind": "investigate",
        "action": "Examine current active queries and lock wait queues on main-db.",
        "check_first": "Check the current database process list."
      }
    ]
  },
  "caveats": [
    "A second review blamed main-db instead of message-queue. Check both; the first answer is under escalation."
  ]
}
```

## Results

A generator writes logs for 9 services and 8 kinds of fault, together with the right answers. Each result below is one
run per scenario on `gemini-3.5-flash-lite`, so differences of a few scenarios can be chance.

### The classifier alone

"Simple rule" uses no LLM: it blames the service whose trouble started first.

| Scenarios | Right root cause | Simple rule |
|---|---|---|
| Plain faults | 24/24 | 14/24 |
| Vaguer error messages | 24/24 | 14/24 |
| A harmless problem comes first (false lead) | 67/72 | 0/72 |
| False lead, and errors often do not say which service failed (messy) | 60/72 | 0/72 |
| The broken service logged nothing at all | 18/24 | 0/24 |

The last two rows use the current instructions and the first three an earlier version, before the rule about silent
services was added. On 72 other false-lead scenarios the earlier version also scored 67/72. Severity was right in every
scenario in the table, and in 69 of those other 72.

### With the senior engineer

Tested on the 28 messy cases where the classifier's confidence was 0.9 or lower:

| Senior's instructions | Cases | Right before | Right after | Fixed | Broken |
|---|---|---|---|---|---|
| First version | 28 | 16 | 18 | 3 | 1 |
| Current version | 12 of 28 so far | 7 | 12 | 5 | 0 |

The first version scored 10 on those same 12 cases. The current version was written after studying the first version's
mistakes on these cases, so 12 out of 12 is not proof that it works on new ones.

**Still to do:** the other 16 cases, scenarios the senior has never seen, and the whole system against the classifier
alone.

## What broke, and what I learned

- **The first tests were too easy.** The classifier got 24 of 24, so no change could show an improvement. Vaguer messages
  did not make it harder. A harmless problem just before the real one did.
- **"It started first" fools the model.** In the first false-lead run, 4 of the 5 wrong answers blamed `main-db`, whose own
  small problem had come first.
- **LLMs are bad at judging severity.** The model was right in 6 of 24 cases. Counting failed user requests in code was
  right in 24 of 24.
- **A silent service was invisible.** When the broken service logged nothing, the classifier found it in 1 of 24 cases.
  Telling it that silence can be a clue raised that to 18, without hurting the messy set (58 before, 60 after).
- **Two agents agreeing is not proof.** With the first instructions, when junior and senior agreed they were right in 13
  of 20 cases. So the report never says "confirmed".
- **A map of which service calls which did not help.** The score stayed at 67/72, so the map is optional.
- **An agent ignored its tools.** Asked to investigate and fill in a structured answer in one task, the senior answered
  without looking anything up. Splitting this into two tasks fixed it.
- **Hidden retries multiply.** Several layers of the software each retried failed requests, so one request could turn
  into 21. Now one place decides.

## What a run costs

This project has only used free tiers. Langfuse estimates what two full runs, both including the senior, would have cost
at list prices on `gemini-3.1-flash-lite`:

| Run | Tokens | Estimated cost | Senior's share |
|---|---|---|---|
| Database slowdown | about 42,000 | $0.013 | 56% |
| Memory leak | about 59,000 | $0.017 | 64% |

The senior costs more than everything else together, which is why it only sees unsure cases. In tests on 144 scenarios,
the 0.9 limit sent a third of them to the senior and caught 15 of the classifier's 19 mistakes.

## Try it

You need Python 3.11 or newer and a free [Google AI Studio](https://aistudio.google.com/apikey) key.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env    # then put your key in GEMINI_API_KEY

# Make the log from the example above, then triage it
python -m generator.generate --category db_slowdown --difficulty easy --seed 101 --messy
python -m log_triage.flow data/sample_logs/db_slowdown-easy-s101-false-lead-messy.log report.json
```

Your answer may differ from the example. Add `--no-senior` to skip the second look. The other settings are explained in
[.env.example](.env.example).

**Tracing (optional).** Put [Langfuse](https://langfuse.com) keys in `.env` to see every step, prompt, tool call and
token count of a run. This sends prompts, including log lines, to Langfuse.

**Tests and evals**

```bash
pytest -q                                                 # no API key needed, takes about 2 minutes
python -m evals.score evals/results/gemini-messy.jsonl    # score a saved run, no API key needed
python -m evals.run my-results.jsonl --messy --seeds 3    # a new run: 72 scenarios, about 145 requests
```

`evals.run` tests the classifier without the senior. If it stops, for example at a daily limit, run the same command
again to continue.

## Where things are

| Folder | What is in it |
|---|---|
| [src/log_triage/](src/log_triage/) | The application. Start with [flow.py](src/log_triage/flow.py) |
| [generator/](generator/) | Makes the synthetic logs and the right answers |
| [evals/](evals/) | Runs and scores the tests. Every saved result is in [evals/results/](evals/results/) |
| [tests/](tests/) | Tests for the code, without an LLM |

## Limits

- The logs are synthetic. Real logs are messier, and nothing here has been tested on them.
- It expects one line format, `<ISO time> <service> <LEVEL> <message>`, and one incident per log.
- Severity is measured from requests to a service called `frontend`. Without one, it is reported as unknown.
- Log text goes into the prompts, so a malicious log line could mislead an agent. The agents' tools can only read, so it
  could cause a wrong answer but not an action.
