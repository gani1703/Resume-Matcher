"""Step 2b: pull structured facts (skills with section weights, years of experience, education) out of text."""
import re
from dataclasses import dataclass, field
from typing import Dict

from .skills import extract_skills

RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|\u2013|to)\s*\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)", re.I)
YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)

SECTION_HEADER_RE = re.compile(
    r"^\s*(?:#+\s*)?"
    r"(skills?|technical skills?|core competencies|technologies|"
    r"experience|work experience|professional experience|employment|"
    r"education|academic background|qualifications|"
    r"projects?|personal projects?|academic projects?|key projects?)"
    r"\s*[:\-]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Relative signal weights (normalised so Experience = 1.0, Projects = 0.85, Skills-only = 0.70)
SECTION_WEIGHTS: Dict[str, float] = {
    "experience": 1.0,
    "projects": 0.85,
    "skills": 0.70,
    "education": 0.60,
    "other": 1.0,
}

INTERNSHIP_RE = re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.I)
PROJECT_RE = re.compile(r"\bprojects?\b", re.I)

# (level, patterns): 4 = PhD, 3 = Master's, 2 = Bachelor's, 1 = Diploma
EDU_LEVELS = [
    (4, [re.compile(r"\bph\.?\s?d\b|\bdoctorate\b", re.I)]),
    (3, [re.compile(r"\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bmba\b|\bmaster(?:'s|s| of| in)\b", re.I)]),
    (2, [re.compile(r"\bb\.?\s?tech\b|\bb\.?\s?sc\b|\bbachelor", re.I),
         re.compile(r"\bB\.?E\b")]),
    (1, [re.compile(r"\bdiploma\b", re.I)]),
]


@dataclass
class Profile:
    skills: set = field(default_factory=set)
    years: float = 0.0
    education: int = 0
    skill_weights: dict = field(default_factory=dict)
    has_internship: bool = False
    has_projects: bool = False


def _normalise_section(header: str) -> str:
    h = header.lower()
    if re.search(r"skill|competenc|technolog", h):
        return "skills"
    if re.search(r"experience|employment", h):
        return "experience"
    if re.search(r"education|academic|qualification", h):
        return "education"
    if re.search(r"project", h):
        return "projects"
    return "other"


def split_sections(text: str) -> Dict[str, str]:
    """Split resume text into labelled sections (skills, experience, education, projects, other)."""
    matches = list(SECTION_HEADER_RE.finditer(text))
    if not matches:
        return {"other": text}

    sections: Dict[str, str] = {}
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections["other"] = preamble

    for i, m in enumerate(matches):
        sec_name = _normalise_section(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if sec_name in sections:
            sections[sec_name] = f"{sections[sec_name]}\n{body}".strip()
        else:
            sections[sec_name] = body

    return sections


def extract_skill_weights(text: str) -> Dict[str, float]:
    """
    Extract skills along with section-based weights.
    Skills demonstrated in Experience receive higher weight (1.0) than skills
    only listed under Skills (0.70).
    """
    sections = split_sections(text)
    weights: Dict[str, float] = {}
    for sec_name, body in sections.items():
        w = SECTION_WEIGHTS.get(sec_name, 1.0)
        for skill in extract_skills(body):
            if skill not in weights or w > weights[skill]:
                weights[skill] = w
    return weights


def extract_years(text: str, kind: str = "candidate") -> float:
    """Candidates: the largest number of years mentioned. Jobs: the minimum required."""
    if kind == "job":
        text = RANGE_RE.sub(lambda m: f"{m.group(1)} years", text)
    values = [float(v) for v in YEARS_RE.findall(text) if float(v) <= 40]
    if not values:
        return 0.0
    return min(values) if kind == "job" else max(values)


def extract_education(text: str) -> int:
    for level, patterns in EDU_LEVELS:
        if any(p.search(text) for p in patterns):
            return level
    return 0


def build_profile(text: str, kind: str = "candidate") -> Profile:
    skill_weights = extract_skill_weights(text)
    sections = split_sections(text)
    has_internship = bool(INTERNSHIP_RE.search(text))
    has_projects = bool(PROJECT_RE.search(text)) or ("projects" in sections and bool(sections["projects"]))
    return Profile(
        skills=set(skill_weights.keys()),
        years=extract_years(text, kind),
        education=extract_education(text),
        skill_weights=skill_weights,
        has_internship=has_internship,
        has_projects=has_projects,
    )
