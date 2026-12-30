"""Rough body site of a case, by keyword rules on the text that is embedded. Not a clinical label."""
import re

SITES = {
    "Nervous system": r"headache|seizure|brain|cerebr|mening|csf|neuro|hemipar|weakness of (the )?(limb|leg|arm)|altered (mental|conscious)|confusion|spinal cord|encephal",
    "Eye": r"eye|vision|visual|ocular|cornea|conjunctiv|retin|eyelid|orbit",
    "Lung and chest": r"cough|dyspn|breath|lung|pulmonary|pleura|sputum|h(a)?emoptysis|pneumo|chest (pain|ct)|bronch",
    "Heart and vessels": r"murmur|cardiac|heart|valve|aort|endocard|pericard|echocardiogra",
    "Abdomen and liver": r"abdom|epigastr|liver|hepat|jaundice|biliary|gallbladder|spleen|diarrh|bowel|colon|gastr|periton|pancrea",
    "Urinary and genital": r"urin|kidney|renal|dysuria|flank|bladder|scrot|testi|penile|penis|vagin|vulva|uter|ovar|prostat|genital",
    "Skin and soft tissue": r"skin|rash|lesion[s]? (on|of) the (face|arm|leg|hand|foot|back|trunk)|ulcer|nodule[s]? (on|of)|subcutaneous|cellulitis|wound|pruritu|itch|papule|plaque|swelling of the (face|arm|leg|hand|foot)",
    "Bone and joint": r"joint|knee|hip|shoulder|ankle|bone|vertebr|spine|osteo|arthr|back pain",
    "Ear, nose, throat and neck": r"throat|tonsil|ear|hearing|nasal|nose|sinus|neck|oral|mouth|tongue|laryn|pharyn|dental|jaw",
}
PATTERNS = {site: re.compile(rf"\b({pattern})", re.I) for site, pattern in SITES.items()}
NEGATED = re.compile(r"\b(no|not|normal|unremarkable|negative|without|denied|denies)\b", re.I)
# What the patient came with counts most.
WEIGHTS = {"Chief complaint": 3, "Imaging findings": 2, "Physical exam findings": 1}
UNCLEAR = "No clear site"


def body_site(record: str) -> str:
    """The site mentioned most in the complaint, imaging and exam; negated or normal clauses are ignored."""
    scores = dict.fromkeys(SITES, 0)
    for line in record.splitlines():
        field, _, value = line.partition(": ")
        if field in WEIGHTS:
            for clause in re.split(r"[;.]", value):
                if not NEGATED.search(clause):
                    for site, pattern in PATTERNS.items():
                        if pattern.search(clause):
                            scores[site] += WEIGHTS[field]
    best = max(scores, key=scores.get)  # ties go to the first listed site
    return best if scores[best] else UNCLEAR
