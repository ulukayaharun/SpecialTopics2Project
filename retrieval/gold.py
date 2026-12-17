"""Build versioned chunk judgments from fixed occupation and section labels."""
from .chunking import DEFAULT_PROFILE, PROFILES, chunk_documents, load_documents
from .io import DATA, write_jsonl

# Each question targets a specific evidence section. Related documents can still
# be relevant, so these labels should be supplemented by independent review.
AUTHORED = [
    ("15-1252.00", "Occupation overview", "What belongs in a first CV summary for someone who designs and maintains application software?"),
    ("15-1252.00", "Core occupational tasks", "Which responsibilities could demonstrate accountability for an application across its software lifecycle?"),
    ("15-1254.00", "Occupation overview", "Which occupation fits a candidate who builds and maintains sites for the web?"),
    ("15-1254.00", "Core occupational tasks", "What practical duties distinguish web development work from general graphic design?"),
    ("15-1212.00", "Occupation overview", "What job focuses on protecting an organization's computer networks from security incidents?"),
    ("15-1212.00", "Core occupational tasks", "Which routine activities would show hands-on information security work on a resume?"),
    ("15-1211.00", "Occupation overview", "What career matches assessing current business computing processes and proposing better ones?"),
    ("15-1242.00", "Occupation overview", "Which occupation looks after databases so the information stays available and protected?"),
    ("15-1242.00", "Core occupational tasks", "What operational tasks should an applicant show for a role managing production databases?"),
    ("15-1244.00", "Occupation overview", "Which role is responsible for the ongoing operation of an organization's computer networks and servers?"),
    ("15-1241.00", "Occupation overview", "Which occupation designs the blueprint for an organization's data communications network?"),
    ("15-1232.00", "Occupation overview", "Where does troubleshooting end users' hardware and software problems fit as a career?"),
    ("15-1251.00", "Occupation overview", "Which role turns specifications into code and tests that code?"),
    ("15-2051.00", "Occupation overview", "Which occupation extracts insights from large data collections with statistical and computational methods?"),
    ("15-2051.00", "Core occupational tasks", "Which recurring responsibilities would demonstrate practical data science experience?"),
    ("15-2031.00", "Occupation overview", "Which job uses mathematical models to choose between operational alternatives?"),
    ("15-2031.00", "Core occupational tasks", "Which responsibilities show that an applicant can formulate and solve decision problems quantitatively?"),
    ("15-2041.00", "Occupation overview", "Which career specializes in developing or applying statistical methods to interpret numerical evidence?"),
    ("13-1161.00", "Occupation overview", "Which occupation examines customer demand, consumer preferences and market conditions?"),
    ("13-1161.00", "Core occupational tasks", "What activities could a candidate cite to show direct experience researching a firm's market?"),
    ("13-1111.00", "Occupation overview", "Which career studies organizational procedures and recommends ways to improve efficiency?"),
    ("13-1111.00", "Core occupational tasks", "What duties provide evidence that an analyst can improve an organization's way of working?"),
    ("13-1082.00", "Occupation overview", "Which occupation coordinates budgets, timelines and staffing for a project?"),
    ("13-1081.00", "Occupation overview", "Which career handles the movement and lifecycle of a product through its supply chain?"),
    ("13-1081.00", "Core occupational tasks", "Which duties belong on a CV focused on logistics and supply-chain coordination?"),
]
SYNTHETIC = {
    "15-1254.00": "built and maintained commercial websites",
    "15-1212.00": "protecting critical systems from digital threats",
    "15-1211.00": "improving company workflows by analyzing existing information systems",
    "15-1242.00": "keeping enterprise data stores accessible and secure",
    "15-1244.00": "maintaining reliable network and server infrastructure",
    "15-1241.00": "designing large-scale computer communications networks",
    "15-1232.00": "helping staff resolve technical problems on their computers",
    "15-2051.00": "finding patterns in datasets and using them to build models",
    "13-1082.00": "organizing resources and deadlines across a project",
    "13-1161.00": "studying customer behavior and potential product demand",
}


def build_gold(chunks):
    specifications = [(code, section, query, "authored") for code, section, query in AUTHORED]
    specifications.extend(
        (code, "Occupation overview", f"My work involves {description}. Which career fits my experience?", "synthetic")
        for code, description in SYNTHETIC.items()
    )
    for index, (code, section, query, origin) in enumerate(specifications, start=1):
        matching = [
            chunk["chunk_id"] for chunk in chunks
            if chunk["doc_id"] == f"onet_{code}" and chunk["section"] == section
        ]
        if not matching:
            raise ValueError(f"Missing evidence for {code}: {section}")
        yield {"query_id": f"q{index:02}", "query": query, "relevant_chunk_ids": matching,
               "note": f"Direct evidence in occupation {code}, section: {section}.",
               "query_origin": origin, "annotation_status": "provisional_single_pass"}


def main():
    documents = load_documents()
    for profile in PROFILES:
        rows = list(build_gold(chunk_documents(documents, profile)))
        name = "gold_set.jsonl" if profile == DEFAULT_PROFILE else f"gold_set-{profile}.jsonl"
        write_jsonl(DATA / name, rows)
    print(f"{len(rows)} provisional queries in each chunking profile.")


if __name__ == "__main__":
    main()
