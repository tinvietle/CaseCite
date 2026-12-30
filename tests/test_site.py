from casecite.site import UNCLEAR, body_site


def test_complaint_outweighs_imaging():
    record = "Chief complaint: headache and seizure\nImaging findings: nodule in the lung"
    assert body_site(record) == "Nervous system"


def test_normal_and_negated_findings_are_ignored():
    assert body_site("Imaging findings: Chest CT of the lungs normal; no liver lesion") == UNCLEAR
