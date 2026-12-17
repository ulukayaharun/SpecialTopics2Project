"""Collect occupation profiles and structured job advertisements."""
import ast
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

from .io import CACHE, DATA, fetch, write_jsonl

OCCUPATIONS = {
    "15-1252.00": "technology", "15-1254.00": "technology", "15-1212.00": "technology",
    "15-1211.00": "technology", "15-1242.00": "technology", "15-1244.00": "technology",
    "15-1241.00": "technology", "15-1232.00": "technology", "15-1251.00": "technology",
    "15-2051.00": "data", "15-2031.00": "data", "15-2041.00": "data",
    "13-1161.00": "business", "13-1111.00": "business", "13-1082.00": "business",
    "13-1081.00": "business",
}
ONET = "https://www.onetcenter.org/dl_files/database/db_31_0_csv"
HF_ID = "lukebarousse/data_jobs"
HF_URL = f"https://huggingface.co/datasets/{HF_ID}"


def onet_table(name):
    filename = name.lower().replace(' ', '_') + '.csv'
    path = fetch(f"{ONET}/{filename}", CACHE / "onet" / filename)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def collect_profiles():
    with ThreadPoolExecutor(max_workers=3) as pool:
        occupations, tasks, zones = pool.map(onet_table, ("Occupation Data", "Task Statements", "Job Zones"))
    duties = defaultdict(list)
    for row in tasks:
        if row["O*NET-SOC Code"] in OCCUPATIONS and row.get("Task Type") == "Core":
            duties[row["O*NET-SOC Code"]].append(row["Task"])
    zone_by_code = {row["O*NET-SOC Code"]: row["Job Zone"] for row in zones}
    profiles = []
    for row in occupations:
        code = row["O*NET-SOC Code"]
        if code not in OCCUPATIONS:
            continue
        title = row["Title"]
        sections = [
            {"section": "Occupation overview", "text": f"{title}. {row['Description']}"},
            {"section": "Core occupational tasks", "text": f"{title}. " + " ".join(duties[code])},
        ]
        if code in zone_by_code:
            sections.append({"section": "Preparation", "text": f"{title}. O*NET Job Zone {zone_by_code[code]}."})
        profiles.append({"doc_id": f"onet_{code}", "title": title, "sector": OCCUPATIONS[code],
                         "source": f"https://www.onetonline.org/link/summary/{code}",
                         "doc_type": "career_guide", "license": "O*NET 31.0 CC BY 4.0",
                         "sections": sections})
    if len(profiles) != len(OCCUPATIONS):
        raise ValueError("One or more selected occupation codes are missing")
    return profiles


def collect_jobs():
    jobs, seen = [], set()
    for offset in range(0, 500, 100):
        params = urlencode({"dataset": HF_ID, "config": "default", "split": "train",
                            "offset": offset, "length": 100})
        path = fetch(f"https://datasets-server.huggingface.co/rows?{params}",
                     CACHE / "hf" / f"rows-{offset}.json")
        for entry in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            row = entry["row"]
            skills = ast.literal_eval(row.get("job_skills") or "[]")
            if not skills or row.get("job_country") not in {"United States", "United Kingdom", "Canada", "Australia"}:
                continue
            title = row["job_title"].strip()
            if not title or (title.lower(), tuple(skills)) in seen:
                continue
            seen.add((title.lower(), tuple(skills)))
            source = f"{HF_URL}/viewer/default/train?row={entry['row_idx']}"
            sections = [
                {"section": "Skills", "text": f"Role: {title}. Listed skills: {', '.join(skills)}."},
                {"section": "Listing details", "text": f"Role: {title}. Country: {row['job_country']}. "
                 f"Role family: {row['job_title_short']}. Schedule: {row.get('job_schedule_type') or 'unspecified'}."},
            ]
            jobs.append({"doc_id": f"hf_{entry['row_idx']:06}", "title": title, "source": source,
                         "doc_type": "job_posting", "sector": "data", "license": "Apache-2.0 (dataset card)",
                         "dataset_row": entry["row_idx"], "skills": skills, "sections": sections})
            if len(jobs) == 40:
                return jobs
    raise ValueError(f"Expected 40 unique English-market postings, found {len(jobs)}")


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        profiles = pool.submit(collect_profiles)
        postings = pool.submit(collect_jobs)
        guides, jobs = profiles.result(), postings.result()
    write_jsonl(DATA / "raw" / "guides.jsonl", guides)
    write_jsonl(DATA / "raw" / "jobs.jsonl", jobs)
    print(f"Collected {len(guides)} guides and {len(jobs)} postings.")


if __name__ == "__main__":
    main()
