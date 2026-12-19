"""Download project columns from the Chicago Data Portal as monthly CSV files."""

import argparse
import csv
import fcntl
import gzip
import io
import json
import logging
import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cached_property
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SOURCE = "https://data.cityofchicago.org/resource/ajtu-isnz.csv"
FIELDS = (
    "trip_id",
    "trip_start_timestamp",
    "pickup_community_area",
    "dropoff_community_area",
    "trip_seconds",
)
# The v2.1 API accepts this limit; a second page handles months above it.
PAGE_SIZE = 1_000_000
ATTEMPTS = 4
REQUEST_TIMEOUT = 100
MAX_BACKOFF = 120
RETRYABLE_STATUS = frozenset((408, 425, 429, 500, 502, 503, 504))
TRANSFER_ERRORS = (OSError, EOFError, HTTPException, csv.Error, UnicodeError)
DOWNLOAD_ERRORS = (*TRANSFER_ERRORS, ValueError)
FILE_SIZE = "bytes"
LAST_DAY_IN_FEBRUARY = 28
LOGGER = logging.getLogger(__name__)


def month_after(day: date) -> date:
    last_week = day.replace(day=LAST_DAY_IN_FEBRUARY)
    return (last_week + timedelta(weeks=1)).replace(day=1)


@contextmanager
def request_csv(query: dict[str, str | int]) -> Iterator[Iterator[list[str]]]:
    headers = {
        "Accept": "text/csv",
        "Accept-Encoding": "gzip",
        "User-Agent": "Chicago-taxi-duration/1.0",
    }
    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        headers["X-App-Token"] = token
    request = Request(f"{SOURCE}?{urlencode(query)}", headers=headers)
    with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        if response.headers.get_content_type() != "text/csv":
            raise OSError("Сервер вернул ответ другого формата вместо CSV")
        encoding = response.headers.get("Content-Encoding")
        body = gzip.GzipFile(fileobj=response) if encoding == "gzip" else response
        with io.TextIOWrapper(body, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if tuple(next(reader, ())) != FIELDS:
                raise OSError("Заголовок ответа не совпадает с ожидаемыми столбцами CSV")
            yield reader


def sql_text(text: str) -> str:
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


@dataclass(frozen=True)
class MonthQuery:
    start: date
    sample: int | None

    @cached_property
    def end(self) -> date:
        return month_after(self.start)

    @cached_property
    def name(self) -> str:
        return self.start.strftime("%Y-%m")

    @cached_property
    def boundaries(self) -> tuple[str, str]:
        return f"{self.start}T00:00:00", f"{self.end}T00:00:00"

    def page(self, cursor: tuple[str, ...] | None, limit: int) -> dict[str, str | int]:
        lower, upper = map(sql_text, self.boundaries)
        where = f"trip_start_timestamp >= {lower} AND trip_start_timestamp < {upper}"
        if cursor:
            timestamp, trip_id = map(sql_text, cursor)
            where = (
                f"{where} AND (trip_start_timestamp > {timestamp} OR "
                f"(trip_start_timestamp = {timestamp} AND trip_id > {trip_id}))"
            )
        # Sorting by ID spreads the smoke-test sample across the month.
        order = "trip_start_timestamp,trip_id" if self.sample is None else "trip_id"
        return {"$select": ",".join(FIELDS), "$where": where, "$order": order, "$limit": limit}

    def position(self, row: list[str], previous: tuple[str, ...] | None) -> tuple[str, ...]:
        lower, upper = self.boundaries
        if len(row) != len(FIELDS) or not row[0] or not lower <= row[1] < upper:
            raise ValueError(f"Сервер вернул строку с неверным ID или временем вне {self.name}")
        key = (row[1], row[0]) if self.sample is None else (row[0],)
        if previous and key <= previous:
            raise ValueError(f"Нарушен порядок поездок за {self.name}")
        return key


def month_rows(month: MonthQuery) -> Iterator[list[str]]:
    limit = month.sample or PAGE_SIZE
    cursor = None
    while True:
        count = 0
        with request_csv(month.page(cursor, limit)) as rows:
            for row in rows:
                cursor = month.position(row, cursor)
                count += 1
                yield row
        if count > limit:
            raise ValueError(f"Сервер превысил лимит строк за {month.name}")
        if count < limit or month.sample:
            return


def retry_delay(error: Exception, attempt: int) -> int:
    if not isinstance(error, HTTPError):
        return 2**attempt
    error.close()
    if error.code not in RETRYABLE_STATUS:
        raise error
    retry_after = error.headers.get("Retry-After", "")
    return min(int(retry_after), MAX_BACKOFF) if retry_after.isdecimal() else 2**attempt


def download_month(output: Path, month: MonthQuery) -> dict:
    for attempt in range(ATTEMPTS):
        try:
            return write_month(output, month)
        except TRANSFER_ERRORS as error:
            delay = retry_delay(error, attempt)
            if attempt == ATTEMPTS - 1:
                raise
            LOGGER.warning("%s: повтор после ошибки %s", month.name, error)
            sleep(delay)
    raise AssertionError("Запрос не был выполнен")


@contextmanager
def atomic_writer(destination: Path) -> Iterator[io.TextIOBase]:
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
    )
    temporary_path = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_month(output: Path, month: MonthQuery) -> dict:
    destination = output / f"{month.name}.csv"
    daily_counts: Counter[str] = Counter()
    with atomic_writer(destination) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for row in month_rows(month):
            writer.writerow(row)
            daily_counts[row[1][:10]] += 1
        if not daily_counts:
            raise ValueError(f"За {month.name} CSV содержит только заголовок")

    for offset in range((month.end - month.start).days):
        day = month.start + timedelta(days=offset)
        daily_counts.setdefault(day.isoformat(), 0)
    return {
        "file": destination.name,
        "rows": sum(daily_counts.values()),
        FILE_SIZE: destination.stat().st_size,
        "daily_counts": dict(sorted(daily_counts.items())),
        "missing_days": [day for day, count in sorted(daily_counts.items()) if count == 0],
        "retrieved_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def store_manifest(path: Path, manifest: dict) -> None:
    with atomic_writer(path) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")


def load_manifest(path: Path, start: date, end: date, sample: int | None) -> dict:
    settings = {
        "source": SOURCE,
        "columns": list(FIELDS),
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "sample_per_month": sample,
    }
    if not path.exists():
        return {**settings, "months": {}}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if any(manifest.get(key) != expected for key, expected in settings.items()):
        raise ValueError(f"Для этих параметров выбери другой каталог вместо {path.parent}")
    return manifest


def pending_months(
    output: Path, stored_months: dict, initial: MonthQuery, end: date
) -> list[MonthQuery]:
    pending = []
    month = initial
    while month.start < end:
        recorded = stored_months.get(month.name)
        destination = output / f"{month.name}.csv"
        if (
            not recorded
            or not destination.is_file()
            or recorded[FILE_SIZE] != destination.stat().st_size
        ):
            pending.append(month)
            stored_months.pop(month.name, None)
        month = MonthQuery(month.end, month.sample)
    return pending


def fetch_months(path: Path, manifest: dict, queries: list[MonthQuery], workers: int) -> list[str]:
    errors = []
    stored_months = manifest["months"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(download_month, path.parent, query): query.name for query in queries}
        for finished in as_completed(tasks):
            name = tasks[finished]
            try:
                stats = finished.result()
            except DOWNLOAD_ERRORS as error:
                errors.append(name)
                LOGGER.error("%s: %s", name, error)
                continue
            stored_months[name] = stats
            store_manifest(path, manifest)
            LOGGER.info("%s: %s строк, %s байт", name, stats["rows"], stats[FILE_SIZE])
    return errors


def require_daily_coverage(stored_months: dict) -> None:
    missing_days = []
    for stats in stored_months.values():
        missing_days.extend(stats["missing_days"])
    if missing_days:
        days = ", ".join(sorted(missing_days))
        raise ValueError(f"В выгрузке отсутствуют записи за следующие даты: {days}.")


def download(output: Path, start: date, end: date, sample: int | None, workers: int) -> None:
    manifest_path = output / "manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".ingest.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"В {output} уже идёт выгрузка") from error

        manifest = load_manifest(manifest_path, start, end, sample)
        stored_months = manifest["months"]
        queries = pending_months(output, stored_months, MonthQuery(start, sample), end)
        store_manifest(manifest_path, manifest)
        errors = fetch_months(manifest_path, manifest, queries, workers)
        if errors:
            months = ", ".join(sorted(errors))
            raise ValueError(f"Не удалось получить данные за следующие месяцы: {months}.")
        if sample is None:
            require_daily_coverage(stored_months)
        rows = sum(month["rows"] for month in stored_months.values())
        size = sum(month[FILE_SIZE] for month in stored_months.values())
        LOGGER.info("Сохранено %s строк и %s байт в %s", rows, size, output)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Каталог для CSV и manifest.json"
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, required=True, help="Первый день периода"
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, required=True, help="Конец периода без этой даты"
    )
    parser.add_argument(
        "--sample-per-month", type=int, help="Максимум строк за месяц для пробного запуска"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Число месяцев, выгружаемых одновременно"
    )
    args = parser.parse_args()
    if args.start.day != 1 or args.end.day != 1 or args.start >= args.end:
        parser.error(
            "Начало и конец должны быть первыми числами разных месяцев, начало раньше конца"
        )
    if args.sample_per_month is not None and not 1 <= args.sample_per_month <= PAGE_SIZE:
        parser.error(f"Размер выборки должен быть от 1 до {PAGE_SIZE}")
    if args.workers < 1:
        parser.error("Число параллельных выгрузок должно быть положительным")
    try:
        download(args.output, args.start, args.end, args.sample_per_month, args.workers)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка выгрузки: {error}\n")


if __name__ == "__main__":
    main()
