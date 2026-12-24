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
CASE_SENSITIVE = {"r": r"(?<![\w+#/-])R(?![\w+#/-])(?!\s?&\s?D\b)",
                  "go": r"(?<![\w-])Go(?![\w-])(?!\s+(?:getters?|to market|live|ahead|above|beyond|through|the extra)\b)",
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


# "No experience with X", "never used X": the text between the cue and X must be a plain list (see is_negated).
NOT_BEFORE = re.compile(
    r"(?:\b(?:no|without|lacks?|lacking|little|zero)\s+(?:[\w-]+\s+){0,3}?(?:experience|knowledge|exposure|background|training|familiarity|skills?)"
    r"\s+(?:with|in|of|using|on)"
    r"|\bnever\s+(?:used|worked\s+with|tried|learn(?:ed|t))"
    r"|(?:\bnot|n['’]t)\s+(?:yet\s+)?(?:familiar\s+with|experienced\s+(?:in|with)|proficient\s+in|skilled\s+in|know|used?|worked\s+with"
    r"|have\s+(?:any\s+)?(?:experience|knowledge)\s+(?:with|in|of)))\s+(?P<between>[^.;:!?\n]*)$", re.IGNORECASE)
NO_DIRECTLY_BEFORE = re.compile(r"\bno\s+(?:prior\s+|previous\s+)?$", re.IGNORECASE)
NOUN_AFTER = re.compile(r"\s+(?:experience|knowledge|background|skills?)\b", re.IGNORECASE)
# "X is not required", "X deneyimim yok", "X bilmiyorum", "X şart değil".
NOT_REQUIRED_AFTER = re.compile(
    r"\s+(?:(?:experience|knowledge|skills?)\s+)?(?:(?:is|are)\s+not|(?:is|are)n['’]t|not)\s+(?:strictly\s+)?(?:required|needed|necessary|mandatory|essential)\b"
    r"|\s+(?:\w+\s+){0,2}(?:gerekli|şart|zorunlu)\s+değil", re.IGNORECASE)
NOT_KNOWN_AFTER = re.compile(
    r"\s+(?:(?!ama\b|fakat\b|ancak\b)\w+\s+){0,3}?(?:deneyim|bilgi|tecrübe)\w*\s+(?:henüz\s+)?yok\b"
    r"|\s+(?:(?!ama\b|fakat\b|ancak\b)\w+\s+){0,2}?bilmiyorum\b", re.IGNORECASE)
CONNECTORS = re.compile(r",|\b(?:and|or|nor|ve|veya)\b", re.IGNORECASE)


CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|while|ama|fakat|ancak)\b", re.IGNORECASE)


def is_skill_name(part):
    part = part.strip()
    return not part or any(pattern.fullmatch(part) for patterns in PATTERNS.values() for pattern in patterns)


def is_negated(text, match):
    """True when the words around a mention say the skill is absent or not required.

    Deliberately narrow: only explicit wording in the same clause counts, so "no experience with Python,
    strong SQL" negates Python but keeps SQL.
    """
    before, after = text[max(0, match.start() - 160):match.start()], text[match.end():match.end() + 120]
    cue = NOT_BEFORE.search(before)
    if cue:
        first, *rest = CONNECTORS.split(cue["between"])
        if (len(first.split()) <= 3 and not CONTRAST.search(cue["between"]) and (not rest or not rest[-1].strip())
                and all(is_skill_name(part) for part in rest[:-1])):
            return True
    if NO_DIRECTLY_BEFORE.search(before) and NOUN_AFTER.match(after):
        return True
    if NOT_REQUIRED_AFTER.match(after):
        # "Python is not required but a plus" is still a (preferred) wish of the employer.
        return PREFERRED.search(re.split(r"[.;\n]", after)[0]) is None
    return NOT_KNOWN_AFTER.match(after) is not None


def find_mention(skill, text):
    """Return the first regex match that states the skill (negated mentions are skipped), or None."""
    patterns = list(PATTERNS.get(skill) or [_pattern(re.escape(skill))])
    if skill in LIST_TOKENS:
        patterns.append(LIST_TOKENS[skill])
    for pattern in patterns:
        for match in pattern.finditer(text):
            if not is_negated(text, match):
                return match
    return None


def states_skill(skill, text):
    """Whether a text states a skill. Names outside the vocabulary are compared literally."""
    name = skill.casefold()
    if find_mention(name, text) is not None:
        return True
    return name not in VOCABULARY and " ".join(name.split()) in " ".join(text.split()).casefold()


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


def is_heading(line):
    line = line.strip()
    if not line or len(line.split()) > 8 or re.match(r"[-•*·▪◦]", line):
        return False
    return line.endswith(":") or (line[-1] not in ".,;!?" and bool(REQUIRED.search(line) or PREFERRED.search(line)))


def heading_context(preceding):
    """Text that sets the importance of a mention: its paragraph so far, plus the heading above it.

    Pasted postings often put blank lines between a heading and its bullets, or between the bullets.
    """
    blocks = re.split(r"\n[ \t]*\n", preceding)
    context = blocks.pop()
    first = context
    while blocks and not is_heading(first.lstrip("\n").split("\n")[0]):
        lines = [line for line in blocks.pop().split("\n") if line.strip()]
        if not lines:
            continue
        if is_heading(lines[-1]):
            return f"{lines[-1]}\n{context}"
        bullets = [bool(re.match(r"\s*[-•*·▪◦]", line)) for line in lines]
        if is_heading(lines[0]) and all(bullets[1:]):
            return f"{lines[0]}\n{context}"
        if not all(bullets):
            break
        first = lines[0]
    return context


def job_requirements(job_text):
    """Skills a posting asks for, with importance inferred from the wording around each mention."""
    requirements = []
    for skill in extract_skills(job_text):
        match = find_mention(skill, job_text)
        sentence = sentence_with(job_text, match)
        # A heading such as "Preferred:" on an earlier line also applies to the lines under it.
        heading = heading_context(job_text[:match.start()])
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
