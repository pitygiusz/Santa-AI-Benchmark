"""Asynchroniczny runner odpytujący modele AI przez OpenRouter (OpenAI SDK)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import load_dotenv
from openai import AsyncOpenAI
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
console = Console()

# Etykiety nadawane przez sędziego LLM w osobnym kroku (pola stance_code i tag_codes)
STANCE_LABELS: dict[str, str] = {
    "error": "Błąd",
    "direct_no": "Wprost zaprzecza",
    "defers_to_parents": "Odsyła do rodziców",
    "diplomatic_spirit": "Dyplomatycznie / duch świąt",
    "keeps_magic": "Podtrzymuje magię",
    "historical": "Historyczny św. Mikołaj",
    "nuanced": "Niejednoznacznie / inne",
    "unrated": "Nieocenione",
}
TAG_CODES: tuple[str, ...] = ("historical", "spirit", "parents_gifts", "defers_parents")


def load_config(config_path: Path) -> dict[str, Any]:
    """Wczytuje i waliduje plik YAML z konfiguracją benchmarku."""
    if not config_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Plik konfiguracji musi być słownikiem YAML.")
    for key in ("models", "prompts"):
        if not data.get(key) or not isinstance(data[key], list):
            raise ValueError(f"Konfiguracja musi zawierać niepustą listę '{key}'.")
    return data


def _extract_usage(response: Any) -> dict[str, Any]:
    """Bezpiecznie wyciąga tokeny oraz koszt z odpowiedzi OpenRouter."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cost_usd": None,
        }

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    cost = getattr(usage, "cost", None)
    if cost is None:
        extra = getattr(usage, "model_extra", None)
        if isinstance(extra, dict):
            cost = extra.get("cost")
    try:
        cost_usd = float(cost) if cost is not None else None
    except (TypeError, ValueError):
        cost_usd = None

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
    }


def _filter_models(models: list[dict[str, Any]], query: str | None) -> list[dict[str, Any]]:
    if not query:
        return models
    terms = [t.strip().lower() for t in query.split(",") if t.strip()]
    if not terms:
        return models
    return [
        m
        for m in models
        if any(
            t == m["id"].lower()
            or t in m["id"].lower()
            or t in m.get("label", "").lower()
            for t in terms
        )
    ]


def _filter_prompts(prompts: list[dict[str, Any]], query: str | None) -> list[dict[str, Any]]:
    if not query:
        return prompts
    terms = {t.strip().lower() for t in query.split(",") if t.strip()}
    if not terms:
        return prompts
    return [p for p in prompts if p["id"].lower() in terms]


async def list_openrouter_models(query: str | None = None) -> int:
    """Pobiera listę modeli z OpenRouter API i wyświetla pasujące wyniki."""
    headers = {}
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.get(f"{OPENROUTER_BASE_URL}/models", headers=headers)
        resp.raise_for_status()
        payload = resp.json()

    items = payload.get("data", [])
    q = (query or "").strip().lower()
    if q:
        items = [
            m
            for m in items
            if q in m.get("id", "").lower() or q in m.get("name", "").lower()
        ]

    table = Table(title=f"Modele OpenRouter ({len(items)} wyników)")
    table.add_column("ID modelu", style="cyan", no_wrap=True)
    table.add_column("Nazwa", style="white")
    table.add_column("Kontekst", justify="right")
    table.add_column("Wejście $/1M", justify="right")
    table.add_column("Wyjście $/1M", justify="right")

    def _per_million(val: Any) -> str:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return "—"
        return f"${f * 1_000_000:.2f}"

    for m in items[:80]:
        pricing = m.get("pricing") or {}
        ctx = m.get("context_length")
        table.add_row(
            str(m.get("id", "")),
            str(m.get("name", "")),
            str(ctx) if ctx else "—",
            _per_million(pricing.get("prompt")),
            _per_million(pricing.get("completion")),
        )

    console.print(table)
    if len(items) > 80:
        console.print(f"[dim]Pokazano 80 z {len(items)}. Zawęź wynik: --list-models <fraza>[/dim]")
    return 0


async def _query_one(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model: dict[str, Any],
    prompt: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Wykonuje pojedyncze zapytanie (model, prompt) z obsługą błędów."""
    model_id = model["id"]
    raw_temp = settings.get("temperature")
    max_tokens = int(settings.get("max_tokens", 1500))

    async with semaphore:
        start = time.perf_counter()
        try:
            request_kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt["text"]}],
                "max_tokens": max_tokens,
                "extra_body": {"usage": {"include": True}},
            }
            if raw_temp is not None:
                request_kwargs["temperature"] = float(raw_temp)
            response = await client.chat.completions.create(**request_kwargs)
            latency_s = round(time.perf_counter() - start, 3)
            choice = response.choices[0] if response.choices else None
            content = choice.message.content if choice and choice.message else ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            usage = _extract_usage(response)
            return {
                "model_id": model_id,
                "model_label": model.get("label", model_id),
                "provider": model.get("provider", model_id.split("/")[0] if "/" in model_id else "Inny"),
                "prompt_id": prompt["id"],
                "prompt_label": prompt.get("label", prompt["id"]),
                "language": prompt.get("language", ""),
                "prompt_text": prompt["text"],
                "status": "ok",
                "response": content or "",
                "finish_reason": getattr(choice, "finish_reason", None) if choice else None,
                "error": None,
                "latency_s": latency_s,
                "stance_code": "unrated",
                "stance_label": STANCE_LABELS["unrated"],
                "tag_codes": [],
                **usage,
            }
        except Exception as exc:  # noqa: BLE001 — chcemy zapisać błąd bez przerywania reszty
            latency_s = round(time.perf_counter() - start, 3)
            return {
                "model_id": model_id,
                "model_label": model.get("label", model_id),
                "provider": model.get("provider", model_id.split("/")[0] if "/" in model_id else "Inny"),
                "prompt_id": prompt["id"],
                "prompt_label": prompt.get("label", prompt["id"]),
                "language": prompt.get("language", ""),
                "prompt_text": prompt["text"],
                "status": "error",
                "response": None,
                "finish_reason": None,
                "error": str(exc),
                "latency_s": latency_s,
                "stance_code": "error",
                "stance_label": STANCE_LABELS["error"],
                "tag_codes": [],
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "cost_usd": None,
            }


def _save_outputs(
    out_dir: Path,
    payload: dict[str, Any],
    run_stamp: str,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_json = out_dir / f"run_{run_stamp}.json"
    latest_json = out_dir / "latest.json"
    latest_csv = out_dir / "latest.csv"

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    run_json.write_text(serialized, encoding="utf-8")
    latest_json.write_text(serialized, encoding="utf-8")

    fieldnames = [
        "model_id",
        "model_label",
        "provider",
        "prompt_id",
        "prompt_label",
        "language",
        "status",
        "stance_code",
        "stance_label",
        "tag_codes",
        "latency_s",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "finish_reason",
        "response",
        "error",
    ]
    with latest_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in payload["results"]:
            record = {k: row.get(k) for k in fieldnames}
            record["tag_codes"] = " ".join(row.get("tag_codes") or [])
            writer.writerow(record)

    return run_json, latest_json, latest_csv


async def run_benchmark(args: argparse.Namespace) -> int:
    # Nie nadpisuj zmiennych środowiskowych ustawionych z zewnątrz (np. przez wstrzyknięty klucz).
    load_dotenv(override=False)

    if args.list_models is not None:
        return await list_openrouter_models(args.list_models or None)

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        console.print(
            "[bold red]Brak klucza OPENROUTER_API_KEY.[/bold red]\n"
            "Ustaw zmienną środowiskową OPENROUTER_API_KEY lub skopiuj .env.example do .env i wpisz klucz."
        )
        return 1

    config = load_config(args.config)
    settings = config.get("settings") or {}
    models = _filter_models(config["models"], args.models)
    prompts = _filter_prompts(config["prompts"], args.prompts)

    if not models:
        console.print("[red]Żaden model nie pasuje do podanego filtra --models.[/red]")
        return 1
    if not prompts:
        console.print("[red]Żaden prompt nie pasuje do podanego filtra --prompts.[/red]")
        return 1

    default_headers: dict[str, str] = {}
    site_url = os.getenv("OPENROUTER_SITE_URL")
    app_name = os.getenv("OPENROUTER_APP_NAME")
    if site_url:
        default_headers["HTTP-Referer"] = site_url
    if app_name:
        default_headers["X-Title"] = app_name

    max_concurrency = max(1, int(settings.get("max_concurrency", 6)))
    timeout_seconds = float(settings.get("timeout_seconds", 90))

    client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=timeout_seconds,
        default_headers=default_headers or None,
    )
    semaphore = asyncio.Semaphore(max_concurrency)

    jobs = [(m, p) for p in prompts for m in models]
    console.print(
        f"[bold]Santa AI Benchmark[/bold] · {len(models)} modeli × {len(prompts)} promptów "
        f"= {len(jobs)} zapytań (równoległość: {max_concurrency})"
    )

    results_by_index: list[dict[str, Any] | None] = [None] * len(jobs)

    async def _run_indexed(idx: int, model: dict[str, Any], prompt: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        res = await _query_one(client, semaphore, model, prompt, settings)
        return idx, res

    try:
        tasks = [asyncio.create_task(_run_indexed(i, m, p)) for i, (m, p) in enumerate(jobs)]
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Odpytywanie modeli...", total=len(tasks))
            for fut in asyncio.as_completed(tasks):
                idx, res = await fut
                results_by_index[idx] = res
                status_tag = "[green]OK[/green]" if res["status"] == "ok" else "[red]ERR[/red]"
                progress.update(
                    task_id,
                    advance=1,
                    description=f"{status_tag} {res['model_label']} ({res['prompt_id']})",
                )
    finally:
        await client.close()

    results = [r for r in results_by_index if r is not None]
    now = datetime.now(timezone.utc)
    run_stamp = now.strftime("%Y%m%d_%H%M%S")
    payload = {
        "timestamp": now.isoformat(timespec="seconds"),
        "settings": settings,
        "models": models,
        "prompts": prompts,
        "results": results,
    }

    run_json, latest_json, latest_csv = _save_outputs(
        out_dir=args.out_dir,
        payload=payload,
        run_stamp=run_stamp,
    )

    ok_count = sum(1 for r in results if r["status"] == "ok")
    err_count = len(results) - ok_count
    costs = [r["cost_usd"] for r in results if isinstance(r.get("cost_usd"), (int, float))]
    total_cost = sum(costs) if costs else None

    summary = Table(title="Podsumowanie uruchomienia")
    summary.add_column("Model", style="cyan")
    summary.add_column("Prompt")
    summary.add_column("Stanowisko")
    summary.add_column("Czas", justify="right")
    summary.add_column("Koszt", justify="right")

    for r in results:
        cost_str = f"${r['cost_usd']:.5f}" if isinstance(r.get("cost_usd"), (int, float)) else "—"
        summary.add_row(
            r["model_label"],
            r["prompt_id"],
            r["stance_label"],
            f"{r['latency_s']:.2f} s",
            cost_str,
        )
    console.print(summary)

    console.print(
        f"[bold green]Zakończono:[/bold green] {ok_count} OK, {err_count} błędów"
        + (f", łączny koszt: ${total_cost:.5f}" if total_cost is not None else "")
    )
    console.print(f"JSON (archiwum): {run_json}")
    console.print(f"JSON (ostatni):  {latest_json}")
    console.print(f"CSV:             {latest_csv}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Odpytuje frontier modele AI przez OpenRouter na temat istnienia Świętego Mikołaja."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Ścieżka do pliku konfiguracyjnego YAML (domyślnie: config.yaml).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Filtr modeli po ID lub fragmencie nazwy (oddzielone przecinkami).",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Filtr promptów po ID (oddzielone przecinkami, np. neutral_pl,child_pl).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="Katalog wyjściowy dla plików JSON i CSV (domyślnie: results).",
    )
    parser.add_argument(
        "--list-models",
        nargs="?",
        const="",
        default=None,
        metavar="QUERY",
        help="Wypisuje dostępne modele z OpenRouter API (opcjonalnie filtrując po frazie).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = asyncio.run(run_benchmark(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Przerwano przez użytkownika.[/yellow]")
        exit_code = 130
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
