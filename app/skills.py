"""Skill vocabulary and extraction shared by the parser, gap analysis and citation binding.

The vocabulary covers every skill listed in the job-posting corpus (data/raw/jobs.jsonl)
plus the soft, domain and certification skills that appear in the O*NET career guides.
Extraction is deterministic, so the same CV always yields the same skills.
"""
import re

# canonical name -> (category, extra regex aliases). The canonical name itself is always an alias.
VOCABULARY = {
    # programming languages and core technical skills
    "python": ("technical", []), "sql": ("technical", [r"t-sql", r"pl/sql"]),
    "java": ("technical", []), "scala": ("technical", []), "c++": ("technical", [r"cpp"]),
    "javascript": ("technical", [r"js", r"node\.?js"]), "typescript": ("technical", []),
    "r": ("technical", []), "go": ("technical", [r"golang"]), "ruby": ("technical", []),
    "matlab": ("technical", []), "sas": ("technical", []), "bash": ("technical", [r"shell scripting"]),
    "html": ("technical", []), "css": ("technical", []), "c#": ("technical", [r"\.net"]),
    "machine learning": ("technical", [r"ml models?", r"makine öğren\w*"]), "deep learning": ("technical", [r"derin öğrenme"]),
    "nlp": ("technical", [r"natural language processing"]), "statistics": ("technical", [r"statistical", r"istatisti\w*"]),
    "data visualization": ("technical", [r"dashboards?", r"veri görselleştir\w*"]), "data modeling": ("technical", [r"data modelling", r"star[- ]schemas?", r"dimensional model(?:l)?ing", r"veri modell?eme"]),
    "etl": ("technical", [r"elt", r"data pipelines?", r"veri hatt\w*"]), "data warehousing": ("technical", [r"data warehouses?", r"into (?:a|the) warehouse", r"veri ambar\w*"]),
    "a/b testing": ("technical", [r"ab testing", r"experimentation", r"a/b test\w*"]),
    "rest api": ("technical", [r"restful", r"rest apis?"]), "unit testing": ("technical", [r"pytest", r"junit", r"birim test\w*"]),
    "network security": ("technical", [r"firewalls?", r"ağ güvenliğ\w*", r"güvenlik duvar\w*"]), "encryption": ("technical", [r"cryptography", r"encrypt\w*", r"şifreleme\w*", r"kriptograf\w*"]),
    "penetration testing": ("technical", [r"pen testing", r"pentest", r"sızma test\w*"]),
    "vulnerability assessment": ("technical", [r"vulnerability scanning", r"vulnerabilit(?:y|ies)", r"zafiyet\w*", r"güvenlik açığ\w*"]),
    "incident response": ("technical", [r"security incidents?", r"security breaches", r"olay müdahale\w*", r"güvenlik olay\w*"]),
    # tools and platforms
    "pandas": ("tool", []), "numpy": ("tool", []), "scikit-learn": ("tool", [r"sklearn"]),
    "tensorflow": ("tool", []), "keras": ("tool", []), "pytorch": ("tool", []), "nltk": ("tool", []),
    "spark": ("tool", [r"apache spark"]), "pyspark": ("tool", []), "hadoop": ("tool", []),
    "kafka": ("tool", []), "airflow": ("tool", [r"apache airflow"]), "databricks": ("tool", []),
    "snowflake": ("tool", []), "bigquery": ("tool", []), "redshift": ("tool", []),
    "aws": ("tool", [r"amazon web services"]), "azure": ("tool", []), "gcp": ("tool", [r"google cloud"]),
    "docker": ("tool", []), "kubernetes": ("tool", [r"k8s"]), "terraform": ("tool", []),
    "jenkins": ("tool", []), "git": ("tool", [r"github", r"gitlab"]), "linux": ("tool", []),
    "unix": ("tool", []), "windows": ("tool", []), "tableau": ("tool", []), "power bi": ("tool", [r"powerbi"]),
    "looker": ("tool", []), "qlik": ("tool", []), "alteryx": ("tool", []), "excel": ("tool", []),
    "powerpoint": ("tool", []), "mysql": ("tool", []), "postgresql": ("tool", [r"postgres"]),
    "sql server": ("tool", [r"mssql"]), "oracle": ("tool", []), "mongodb": ("tool", [r"mongo"]),
    "cassandra": ("tool", []), "neo4j": ("tool", []), "nosql": ("tool", []), "mlflow": ("tool", []),
    "react": ("tool", [r"react\.?js"]), "flask": ("tool", []), "fastapi": ("tool", []),
    "django": ("tool", []), "jira": ("tool", []), "ms project": ("tool", [r"microsoft project"]),
    "splunk": ("tool", []), "siem": ("tool", []), "wireshark": ("tool", []), "nmap": ("tool", []),
    "sap": ("tool", []),
    # soft skills
    "communication": ("soft", [r"communicat\w*", r"iletişim\w*"]), "teamwork": ("soft", [r"team player", r"collaborat\w*", r"(?:takım|ekip) çalışma\w*"]),
    "leadership": ("soft", [r"led a team", r"team lead\w*", r"mentor\w*", r"liderlik\w*"]),
    "problem solving": ("soft", [r"problem-solving", r"problem çözme\w*"]), "stakeholder management": ("soft", [r"stakeholders?", r"paydaş\w*"]),
    "presentation": ("soft", [r"presentations?", r"presenting", r"sunum\w*"]),
    "time management": ("soft", [r"deadlines?", r"zaman yönetim\w*"]),
    # domain knowledge
    "agile": ("domain", [r"scrum", r"kanban"]), "risk assessment": ("domain", [r"risk analysis", r"risk management", r"risk (?:değerlendirme|analizi|yönetimi)\w*"]),
    "budgeting": ("domain", [r"budgets?", r"bütçe\w*"]), "scheduling": ("domain", [r"schedul\w*", r"zaman çizelge\w*", r"iş planlama\w*"]),
    "procurement": ("domain", [r"satın alma\w*", r"tedarik yönetim\w*"]), "supply chain": ("domain", [r"logistics", r"tedarik zincir\w*", r"lojistik\w*"]),
    "forecasting": ("domain", [r"forecasts?", r"tahminleme\w*"]), "requirements analysis": ("domain", [r"requirements gathering", r"gereksinim analiz\w*"]),
    "iso 27001": ("domain", []), "gdpr": ("domain", [r"kvkk"]), "compliance": ("domain", [r"mevzuat uyum\w*", r"uyumluluk\w*"]),
    # certifications
    "pmp": ("certification", [r"project management professional"]),
    "cissp": ("certification", []), "comptia security+": ("certification", [r"security\+"]),
    "aws certified": ("certification", [r"aws certification"]), "scrum master": ("certification", [r"csm"]),
}

# Short or ambiguous names only count in the written form below (case-sensitive).
CASE_SENSITIVE = {"r": r"(?<![\w+#/-])R(?![\w+#/-])", "go": r"(?<![\w-])Go(?![\w-])",
                  "sap": r"(?<![\w-])SAP(?![\w-])", "csm": r"(?<![\w-])CSM(?![\w-])",
                  "js": r"(?<![\w-])JS(?![\w-])", "elt": r"(?<![\w-])ELT(?![\w-])"}


# ... or, in any case, as a separate item of a comma list ("Skills: java, r, go").
LIST_TOKENS = {name: re.compile(r"(?:(?<=, )|(?<=,)|(?<=: ))" + name + r"(?=\s*(?:,|\.?\s*$))", re.IGNORECASE | re.MULTILINE)
               for name in ("r", "go", "sap")}


def _pattern(alias, allow_plural=False):
    # Concepts may appear in plural ("risk assessments"); tool names may not ("excels", "sparks").
    plural = r"(?:s|es)?" if allow_plural and alias[-1:].isalpha() else ""
    return re.compile(r"(?<![\w+#])" + alias + plural + r"(?![\w+#])", re.IGNORECASE)


PATTERNS = {}
for _skill, (_category, _aliases) in VOCABULARY.items():
    compiled = []
    for alias in [re.escape(_skill), *_aliases]:
        key = alias.replace("\\", "")
        if key in CASE_SENSITIVE:
            compiled.append(re.compile(CASE_SENSITIVE[key]))
        else:
            compiled.append(_pattern(alias, _category in ("technical", "domain", "soft")))
    PATTERNS[_skill] = compiled


def category_of(skill):
    return VOCABULARY.get(skill, ("technical", []))[0]


def find_mention(skill, text):
    """Return the first regex match of a skill in text, or None."""
    for pattern in PATTERNS.get(skill, [_pattern(re.escape(skill))]):
        match = pattern.search(text)
        if match:
            return match
    if skill in LIST_TOKENS:
        return LIST_TOKENS[skill].search(text)
    return None


def extract_skills(text):
    """Skills in order of first appearance in the text."""
    found = []
    for skill in VOCABULARY:
        match = find_mention(skill, text)
        if match:
            found.append((match.start(), skill))
    return [skill for _, skill in sorted(found)]


REQUIRED = re.compile(r"\b(required|requirements?|must|essential|minimum|mandatory|need to have|qualifications|gerekli\w*|zorunlu\w*|şart\w*|aranan|olmalı\w*|beklenen|gereklilik\w*)\b", re.I)
PREFERRED = re.compile(r"\b(preferred|nice to have|nice-to-have|a plus|bonus|desirable|advantage|ideally|tercih\w*|artı|avantaj\w*)\b", re.I)


def sentence_with(text, match):
    """The sentence or line that contains a regex match, verbatim."""
    start = max(text.rfind(mark, 0, match.start()) for mark in (". ", "\n", "; ", ": ")) + 1
    ends = [position for position in (text.find(mark, match.end()) for mark in (". ", "\n", "; ")) if position != -1]
    end = min(ends) + 1 if ends else len(text)
    return text[start:end].strip().lstrip("-•*· ").strip()


def job_requirements(job_text):
    """Skills a posting asks for, with importance inferred from the wording around each mention."""
    requirements = []
    for skill in extract_skills(job_text):
        match = find_mention(skill, job_text)
        sentence = sentence_with(job_text, match)
        # A heading such as "Preferred:" on an earlier line also applies to the lines under it.
        preceding = job_text[:match.start()]
        heading = preceding[preceding.rfind("\n\n") + 1:] if "\n\n" in preceding else preceding
        if PREFERRED.search(sentence) or (PREFERRED.search(heading) and not REQUIRED.search(sentence)):
            importance = "nice_to_have"
        elif REQUIRED.search(sentence) or REQUIRED.search(heading):
            importance = "critical"
        else:
            importance = "important"
        requirements.append({"skill": skill, "category": category_of(skill),
                             "importance": importance, "evidence": sentence[:300]})
    return requirements


UPPER = {"sql", "aws", "gcp", "etl", "nlp", "html", "css", "siem", "pmp", "cissp", "sap", "gdpr", "nosql", "r", "rest api"}
SPECIAL = {"nosql": "NoSQL", "scrum master": "Scrum Master", "pytorch": "PyTorch", "tensorflow": "TensorFlow", "javascript": "JavaScript", "typescript": "TypeScript",
           "power bi": "Power BI", "bigquery": "BigQuery", "mongodb": "MongoDB", "mysql": "MySQL",
           "postgresql": "PostgreSQL", "pyspark": "PySpark", "mlflow": "MLflow", "fastapi": "FastAPI",
           "a/b testing": "A/B testing", "comptia security+": "CompTIA Security+", "iso 27001": "ISO 27001",
           "ms project": "MS Project", "sql server": "SQL Server", "neo4j": "Neo4j", "nltk": "NLTK",
           "aws certified": "AWS Certified", "scikit-learn": "scikit-learn", "c++": "C++", "c#": "C#",
           "rest api": "REST API", "go": "Go", "agile": "Agile"}


def pretty(skill):
    """Display name for a canonical (lowercase) skill."""
    if skill in SPECIAL:
        return SPECIAL[skill]
    if skill in UPPER:
        return skill.upper()
    return skill[0].upper() + skill[1:] if skill else skill
