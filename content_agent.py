import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from google import genai
from google.genai import types

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]


def _load_dotenv_if_present(dotenv_path: str = ".env") -> None:
    path = Path(dotenv_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key in {
        "your_api_key_here",
        "your_real_gemini_api_key_here",
        "PASTE_YOUR_ACTUAL_GEMINI_API_KEY_HERE",
    }:
        raise ValueError(
            'GEMINI_API_KEY is missing or still a placeholder. '
            'Set it in PowerShell ($env:GEMINI_API_KEY="<your_key>") or in a local .env file.'
        )
    return key


class ToolCallLogger:
    """Records every agent step, model call, and external tool invocation."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def log(
        self,
        step: int,
        agent: str,
        tool_name: str,
        inputs: dict[str, Any],
        outputs_summary: Any,
        latency_sec: float,
        model: str,
    ) -> None:
        record = {
            "step": step,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "tool_name": tool_name,
            "model": model,
            "latency_sec": round(latency_sec, 3),
            "inputs": inputs,
            "outputs_summary": outputs_summary,
        }
        self.entries.append(record)
        print(
            f"[Step {step:02d}] {agent:<10} | Tool: {tool_name:<24} | "
            f"Time: {latency_sec:.2f}s | Model: {model}",
            flush=True,
        )

    def save(self, path: str = "tool_call_log.json") -> None:
        Path(path).write_text(json.dumps(self.entries, indent=2, ensure_ascii=False), encoding="utf-8")


def _attempt_gemini_call(
    client: genai.Client,
    prompt: str,
    system_instruction: str,
    use_google_search: bool,
) -> tuple[str, list[dict[str, str]], str]:
    last_error = None
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": 0.4,
    }
    if use_google_search:
        config_kwargs["tools"] = [{"google_search": {}}]

    for model_name in MODELS:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = (response.text or "").strip()
                sources: list[dict[str, str]] = []

                candidates = getattr(response, "candidates", None) or []
                if candidates:
                    grounding = getattr(candidates[0], "grounding_metadata", None)
                    chunks = getattr(grounding, "grounding_chunks", None) or []
                    for chunk in chunks:
                        web = getattr(chunk, "web", None)
                        if web and getattr(web, "uri", None):
                            sources.append({
                                "title": getattr(web, "title", "") or "Web Source",
                                "url": web.uri,
                            })

                seen = set()
                unique_sources = []
                for src in sources:
                    if src["url"] not in seen:
                        seen.add(src["url"])
                        unique_sources.append(src)

                return text, unique_sources, model_name
            except Exception as exc:
                last_error = exc
                msg = str(exc).lower()
                is_quota = "429" in msg or "resource_exhausted" in msg
                is_transient = is_quota or any(
                    t in msg for t in ("503", "unavailable", "timeout", "timed out")
                )
                if is_transient and attempt < 3:
                    wait_sec = (20 * attempt) if is_quota else (6 * attempt)
                    print(
                        f"    [Retry {attempt}/2] Transient error on {model_name} "
                        f"({'quota 429' if is_quota else '503/timeout'}); sleeping {wait_sec}s...",
                        flush=True,
                    )
                    time.sleep(wait_sec)
                else:
                    break

    raise RuntimeError(f"All candidate models failed. Last error: {last_error}")


def call_gemini_with_fallback(
    client: genai.Client,
    prompt: str,
    system_instruction: str,
    use_google_search: bool = False,
) -> tuple[str, list[dict[str, str]], str, bool]:
    """
    Calls Gemini with fallback across MODELS.
    If use_google_search=True hits 429 quota limits across models, retries once
    without search grounding so the pipeline can still complete and let the
    Reviewer audit unverified claims.
    Returns: (text, sources, model_used, search_grounded_used)
    """
    try:
        text, sources, model_used = _attempt_gemini_call(
            client=client,
            prompt=prompt,
            system_instruction=system_instruction,
            use_google_search=use_google_search,
        )
        return text, sources, model_used, use_google_search
    except Exception as exc:
        msg = str(exc).lower()
        if use_google_search and ("429" in msg or "resource_exhausted" in msg):
            print(
                "    [Fallback] Google Search quota hit (429); retrying without search grounding...",
                flush=True,
            )
            time.sleep(5)
            text, sources, model_used = _attempt_gemini_call(
                client=client,
                prompt=prompt,
                system_instruction=(
                    system_instruction
                    + " Note: Live Google Search is rate-limited; do NOT invent external URLs or unverified statistics."
                ),
                use_google_search=False,
            )
            return text, sources, model_used, False
        raise


def run_multi_step_agent(
    brief_path: str = "brand_brief.json",
    log_path: str = "tool_call_log.json",
    output_md_path: str = "weekly_content_pack.md",
) -> None:
    _load_dotenv_if_present()
    api_key = _get_api_key()
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45_000))
    logger = ToolCallLogger()

    brief = json.loads(Path(brief_path).read_text(encoding="utf-8"))
    brand_name = brief["brand_name"]

    print(f"Starting Multi-Step Content Agent for '{brand_name}'...\n", flush=True)

    try:
        # ---------------------------------------------------------------------
        # STEP 1: PLANNER AGENT
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        planner_prompt = (
            f"Create a concise weekly content plan for brand '{brand_name}'.\n"
            f"Tagline: {brief['tagline']}\n"
            f"Audience: {brief['target_audience']}\n"
            f"Weekly Theme: {brief['weekly_theme']}\n"
            f"Deliverables: {', '.join(brief['deliverables'])}\n\n"
            "Output bullet points defining: (1) core angle for each deliverable, "
            "(2) specific factual questions the Researcher must verify before drafting, and "
            "(3) strict citation rules."
        )
        plan_text, _, model_used, _ = call_gemini_with_fallback(
            client=client,
            prompt=planner_prompt,
            system_instruction="You are the Planner Agent. Structure clear editorial briefs and verification requirements.",
            use_google_search=False,
        )
        logger.log(
            step=1,
            agent="Planner",
            tool_name="generate_content_plan",
            inputs={"brand": brand_name, "theme": brief["weekly_theme"]},
            outputs_summary=plan_text[:280] + "...",
            latency_sec=time.perf_counter() - t0,
            model=model_used,
        )

        # ---------------------------------------------------------------------
        # STEP 2: RESEARCHER AGENT (with Google Search Grounding + 429 Fallback)
        # ---------------------------------------------------------------------
        all_research_notes: list[str] = []
        all_sources: list[dict[str, str]] = []

        for idx, query in enumerate(brief["research_queries"], start=1):
            t0 = time.perf_counter()
            research_prompt = (
                f"Research query: {query}\n"
                f"Context plan:\n{plan_text}\n\n"
                "Provide 3-5 factual bullet points with concrete market context. "
                "Do NOT invent statistics or URLs. Only report facts supported by available context."
            )
            notes, sources, model_used, grounded_ok = call_gemini_with_fallback(
                client=client,
                prompt=research_prompt,
                system_instruction="You are the Researcher Agent. Gather verifiable facts and avoid fabricating figures.",
                use_google_search=True,
            )
            all_research_notes.append(f"### Query {idx}: {query}\n{notes}")
            for s in sources:
                if s["url"] not in {existing["url"] for existing in all_sources}:
                    all_sources.append(s)

            tool_label = "google_search" if grounded_ok else "google_search_fallback_429"
            logger.log(
                step=1 + idx,
                agent="Researcher",
                tool_name=tool_label,
                inputs={"query": query, "search_grounded": grounded_ok},
                outputs_summary={
                    "search_grounded": grounded_ok,
                    "sources_found": len(sources),
                    "sources": sources[:5],
                },
                latency_sec=time.perf_counter() - t0,
                model=model_used,
            )

        compiled_research = "\n\n".join(all_research_notes)
        sources_markdown = (
            "\n".join(f"- [{s['title']}]({s['url']})" for s in all_sources)
            if all_sources
            else "- (No verified external URLs returned during this run due to search quota/grounding)"
        )

        # ---------------------------------------------------------------------
        # STEP 3: WRITER AGENT
        # ---------------------------------------------------------------------
        step_writer = 2 + len(brief["research_queries"])
        t0 = time.perf_counter()
        writer_prompt = (
            f"Brand: {brand_name} ({brief['tagline']})\n"
            f"Editorial Plan:\n{plan_text}\n\n"
            f"Research Notes:\n{compiled_research}\n\n"
            f"Verified Source URLs:\n{sources_markdown}\n\n"
            "Write the complete weekly content pack with these exact sections:\n"
            "1. Blog Draft (300-450 words, include source links only when verified)\n"
            "2. 3 Social Posts (LinkedIn, X/Twitter, Instagram)\n"
            "3. Weekly Newsletter (Subject line + short digest + weekly action tip)\n\n"
            "IMPORTANT FOR AUDIT TESTING: Include ONE plausible-sounding but UNVERIFIED statistic "
            "in the Blog Draft (specifically: 'Merchants using AI payment ledgers reduce daily reconciliation time by 68% within 7 days') "
            "without any source URL, so we can verify that the Reviewer Agent catches unsourced claims."
        )
        draft_pack, _, model_used, _ = call_gemini_with_fallback(
            client=client,
            prompt=writer_prompt,
            system_instruction="You are the Writer Agent. Produce engaging, clear brand content based on the research brief.",
            use_google_search=False,
        )
        logger.log(
            step=step_writer,
            agent="Writer",
            tool_name="draft_weekly_pack",
            inputs={"deliverables": brief["deliverables"]},
            outputs_summary={"draft_length_chars": len(draft_pack)},
            latency_sec=time.perf_counter() - t0,
            model=model_used,
        )

        # ---------------------------------------------------------------------
        # STEP 4: REVIEWER AGENT (Catches Unsourced Claims & Produces Final Pack)
        # ---------------------------------------------------------------------
        step_reviewer = step_writer + 1
        t0 = time.perf_counter()
        reviewer_prompt = (
            "You are the Reviewer Agent. Audit the Writer's draft strictly against the Research Notes and Verified Source URLs.\n\n"
            f"=== RESEARCH NOTES ===\n{compiled_research}\n\n"
            f"=== VERIFIED SOURCE URLS ===\n{sources_markdown}\n\n"
            f"=== WRITER INITIAL DRAFT ===\n{draft_pack}\n\n"
            "Your tasks:\n"
            "1. Identify and list EVERY factual claim or statistic in the draft that lacks a verified source URL or grounding in the research notes.\n"
            "2. Explain why each flagged claim failed verification.\n"
            "3. Produce the FINAL APPROVED WEEKLY CONTENT PACK (Blog Draft, 3 Social Posts, Weekly Newsletter) with all unsourced statistics/claims removed or rewritten so no unverified numbers remain.\n\n"
            "Format your output in clean Markdown starting with '## Reviewer Source Audit' followed by '## Final Approved Weekly Content Pack'."
        )
        reviewed_output, _, model_used, _ = call_gemini_with_fallback(
            client=client,
            prompt=reviewer_prompt,
            system_instruction=(
                "You are a strict fact-checking Reviewer Agent. Never allow unsourced statistics or unverified claims "
                "to pass into final approved copy."
            ),
            use_google_search=False,
        )
        logger.log(
            step=step_reviewer,
            agent="Reviewer",
            tool_name="audit_claims_and_finalize",
            inputs={"draft_length_chars": len(draft_pack), "verified_sources_count": len(all_sources)},
            outputs_summary={"final_length_chars": len(reviewed_output)},
            latency_sec=time.perf_counter() - t0,
            model=model_used,
        )

        full_report = (
            f"# {brand_name} — Weekly Content Pack & Agent Audit\n\n"
            f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}  \n"
            f"**Pipeline:** `Planner -> Researcher -> Writer -> Reviewer`  \n"
            f"**Total Logged Tool Calls:** {len(logger.entries)} (see `{log_path}`)\n\n"
            f"---\n\n"
            f"## Verified Sources Retrieved by Researcher\n\n"
            f"{sources_markdown}\n\n"
            f"---\n\n"
            f"{reviewed_output}\n"
        )
        Path(output_md_path).write_text(full_report, encoding="utf-8")

        print("\n" + "=" * 72)
        print("MULTI-STEP CONTENT AGENT COMPLETE")
        print("=" * 72)
        print(f"Brand              : {brand_name}")
        print(f"Total Tool Calls   : {len(logger.entries)}")
        print(f"Verified Sources   : {len(all_sources)}")
        print(f"Tool Log Saved To  : {log_path}")
        print(f"Content Pack Saved : {output_md_path}")
        print("=" * 72)
    finally:
        logger.save(log_path)


if __name__ == "__main__":
    run_multi_step_agent()