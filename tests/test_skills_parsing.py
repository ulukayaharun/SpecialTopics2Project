"""Skill vocabulary regressions found in the manual hallucination review, and Turkish input support."""
from app.parsers import parse_job, split_cv_sections
from app.skills import extract_skills, job_requirements


def test_star_schema_and_warehouse_count_as_modeling_and_warehousing():
    cv = "- Designed star-schema tables for analytics teams.\n- Built batch ETL pipelines that load sales data into a warehouse."
    skills = extract_skills(cv)
    assert "data modeling" in skills
    assert "data warehousing" in skills


def test_logistics_warehouse_is_not_data_warehousing():
    assert "data warehousing" not in extract_skills("Coordinated supply chain and warehouse operations.")


def test_turkish_posting_title_and_importance():
    job = ("Pozisyon: Bilgi Güvenliği Uzmanı\nAranan nitelikler:\n- Ağ güvenliği deneyimi gereklidir.\n- Python bilgisi şarttır.\n\n"
           "Tercih sebebi:\n- CISSP sertifikası\n- Risk değerlendirmesi deneyimi artı olarak değerlendirilir.")
    assert parse_job(job)["title"] == "Bilgi Güvenliği Uzmanı"
    importance = {r["skill"]: r["importance"] for r in job_requirements(job)}
    assert importance["network security"] == "critical"
    assert importance["python"] == "critical"
    assert importance["cissp"] == "nice_to_have"
    assert importance["risk assessment"] == "nice_to_have"


def test_turkish_cv_sections_and_skills():
    cv = "Özet\nGüvenlik analisti.\nDeneyim\n- Güvenlik olaylarına müdahale ettim, zafiyet taramaları yaptım.\nBeceriler\npython, siem, iletişim"
    sections = split_cv_sections(cv)
    assert set(sections) >= {"summary", "experience", "skills"}
    skills = extract_skills(cv)
    for skill in ("incident response", "vulnerability assessment", "python", "siem", "communication"):
        assert skill in skills
