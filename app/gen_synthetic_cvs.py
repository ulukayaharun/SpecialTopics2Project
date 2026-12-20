"""Generate synthetic CVs (no personal data) and the three demo scenarios.

    python -m app.gen_synthetic_cvs            # data/synthetic_cvs/*.txt + index.jsonl, data/demo/*

Every CV is fictional: the candidate is "Synthetic Candidate NN", employers are generic
("a mid-size retailer") and all numbers are made up. Seeded, so reruns give the same files.
"""
import json
import random

from retrieval.io import DATA

SECTORS = {
    "data_engineering": {
        "roles": ["Data Engineer", "Junior Data Engineer", "Senior Data Engineer"],
        "core": ["python", "sql", "spark", "airflow", "aws", "docker", "kafka", "snowflake", "git", "etl"],
        "tasks": ["built batch ETL pipelines that load sales data into a warehouse",
                  "maintained Airflow DAGs for nightly reporting jobs",
                  "migrated on-premise SQL jobs to a cloud data platform",
                  "designed star-schema tables for analytics teams"],
    },
    "data_science": {
        "roles": ["Data Scientist", "Junior Data Scientist", "Machine Learning Engineer"],
        "core": ["python", "pandas", "scikit-learn", "sql", "statistics", "machine learning",
                 "tensorflow", "tableau", "a/b testing", "git"],
        "tasks": ["trained churn-prediction models on customer data",
                  "analysed A/B test results for a product team",
                  "built dashboards that track model performance",
                  "cleaned and explored survey data for a research group"],
    },
    "security": {
        "roles": ["Information Security Analyst", "Junior SOC Analyst", "Security Engineer"],
        "core": ["network security", "siem", "splunk", "incident response", "linux", "python",
                 "vulnerability assessment", "risk assessment", "wireshark", "comptia security+"],
        "tasks": ["monitored security alerts in a SIEM and escalated incidents",
                  "ran vulnerability scans and tracked remediation tickets",
                  "wrote incident response runbooks for the IT team",
                  "reviewed firewall rules with network administrators"],
    },
    "project_management": {
        "roles": ["Project Coordinator", "Project Management Specialist", "IT Project Manager"],
        "core": ["scheduling", "budgeting", "stakeholder management", "agile", "jira", "excel",
                 "communication", "risk assessment", "ms project", "leadership"],
        "tasks": ["coordinated schedules and deliverables for a software rollout",
                  "tracked project budgets and reported variances to managers",
                  "ran weekly stand-ups and sprint reviews for a product team",
                  "prepared status presentations for client stakeholders"],
    },
    "software": {
        "roles": ["Software Developer", "Junior Web Developer", "Backend Developer"],
        "core": ["python", "javascript", "react", "sql", "git", "docker", "rest api", "unit testing",
                 "linux", "agile"],
        "tasks": ["developed REST API endpoints for an internal tool",
                  "built React components for a customer portal",
                  "wrote unit tests and set up continuous integration",
                  "fixed performance issues in database queries"],
    },
}
LEVELS = {"junior": (0, 2, 5), "mid": (3, 5, 7), "senior": (6, 10, 9)}
EMPLOYERS = ["a mid-size retailer", "a regional bank", "a logistics company", "a university IT department",
             "a healthcare startup", "a public-sector agency", "an e-commerce company", "a telecom provider"]
SCHOOLS = ["BSc in Computer Engineering", "BSc in Industrial Engineering", "BSc in Statistics",
           "BSc in Management Information Systems", "MSc in Data Science", "BSc in Mathematics"]


def make_cv(number, sector, level, rng):
    spec = SECTORS[sector]
    low, high, skill_count = LEVELS[level]
    years = rng.randint(low, high)
    role = spec["roles"][{"junior": 1, "mid": 0, "senior": 2}[level]]
    skills = rng.sample(spec["core"], k=min(skill_count, len(spec["core"])))
    tasks = rng.sample(spec["tasks"], k=3)
    employer = rng.choice(EMPLOYERS)
    experience = [f"- {task[0].upper() + task[1:]}." for task in tasks[:2]]
    if level != "junior":
        experience.append(f"- {tasks[2][0].upper() + tasks[2][1:]}, reducing manual work by {rng.randint(10, 40)}%.")
    lines = [
        f"Synthetic Candidate {number:02}",
        "Summary",
        (f"{role} with {years} year(s) of experience in {sector.replace('_', ' ')}." if role.split()[0] in ("Junior", "Senior")
         else f"{level.capitalize()}-level {role} with {years} year(s) of experience in {sector.replace('_', ' ')}."),
        "",
        "Experience",
        f"{role} - {employer} ({years} years)" if years else f"Intern - {employer} (6 months)",
        *experience,
        "",
        "Projects",
        f"- Portfolio project: {rng.choice(spec['tasks'])} using {skills[0]}.",
        "",
        "Education",
        rng.choice(SCHOOLS),
        "",
        "Skills",
        ", ".join(skills),
    ]
    return {"cv_id": f"synthetic_cv_{number:02}", "sector": sector, "level": level, "role": role,
            "skills": skills, "synthetic": True, "text": "\n".join(lines) + "\n"}


DEMO_JOBS = {
    "data_engineer": (
        "Role: Data Engineer (Cloud Analytics)\n"
        "We are looking for a Data Engineer to build and maintain our analytics platform.\n\n"
        "Requirements:\n"
        "- Strong Python and SQL skills are required.\n"
        "- Must have hands-on experience building ETL pipelines with Apache Airflow.\n"
        "- Experience with Spark and AWS.\n"
        "- Data modeling and data warehousing experience with Snowflake or Redshift.\n\n"
        "Preferred:\n"
        "- Kafka streaming and Docker are a plus.\n"
        "- Terraform is nice to have.\n"
    ),
    "security_analyst": (
        "Role: Information Security Analyst\n"
        "Protect our computer networks and information systems.\n\n"
        "Requirements:\n"
        "- Must have experience with incident response and SIEM tools such as Splunk.\n"
        "- Vulnerability assessment and risk assessment of company systems are required.\n"
        "- Solid knowledge of network security, firewalls and encryption.\n"
        "- Linux administration and Python scripting.\n\n"
        "Preferred:\n"
        "- CISSP or CompTIA Security+ certification is a plus.\n"
        "- Familiarity with ISO 27001 and GDPR compliance is desirable.\n"
    ),
    "project_manager": (
        "Role: IT Project Management Specialist\n"
        "Coordinate the schedule, budget and staffing of software projects.\n\n"
        "Requirements:\n"
        "- Must have experience with scheduling and budgeting of technical projects.\n"
        "- Stakeholder management and clear communication are essential.\n"
        "- Agile / Scrum delivery with Jira.\n"
        "- Risk assessment and status presentations for clients.\n\n"
        "Preferred:\n"
        "- PMP certification is a plus.\n"
        "- MS Project and Excel reporting skills are desirable.\n"
    ),
}
DEMO_CVS = {"data_engineer": ("data_engineering", "mid"), "security_analyst": ("security", "junior"),
            "project_manager": ("project_management", "mid")}


def write_docx(path, text):
    from docx import Document

    document = Document()
    for line in text.splitlines():
        if line in ("Summary", "Experience", "Projects", "Education", "Skills"):
            document.add_heading(line, level=2)
        elif line:
            document.add_paragraph(line)
    document.save(path)


def main():
    rng = random.Random(4312)
    out = DATA / "synthetic_cvs"
    out.mkdir(parents=True, exist_ok=True)
    rows, number = [], 0
    for sector in SECTORS:
        for level in ("junior", "junior", "mid", "mid", "mid", "senior", "senior", "senior"):
            number += 1
            cv = make_cv(number, sector, level, rng)
            (out / f"{cv['cv_id']}.txt").write_text(cv["text"], encoding="utf-8")
            rows.append({key: value for key, value in cv.items() if key != "text"})
    (out / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for offset, (name, job) in enumerate(DEMO_JOBS.items(), start=91):
        folder = DATA / "demo" / name
        folder.mkdir(parents=True, exist_ok=True)
        sector, level = DEMO_CVS[name]
        cv = make_cv(offset, sector, level, random.Random(name))
        (folder / "cv.txt").write_text(cv["text"], encoding="utf-8")
        (folder / "job.txt").write_text(job, encoding="utf-8")
        try:
            write_docx(folder / "cv.docx", cv["text"])
        except ImportError:
            pass
    print(f"{len(rows)} synthetic CVs in {out}; {len(DEMO_JOBS)} demo scenarios in {DATA / 'demo'}")


if __name__ == "__main__":
    main()
