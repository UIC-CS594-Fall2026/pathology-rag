from pathology_rag.data import normalize_answer, qa_type, tag_organs


def test_organ_tags_word_boundaries():
    assert tag_organs("female reproductive system") == ["female_reproductive"]
    assert tag_organs("male reproductive") == ["male_reproductive"]
    assert tag_organs("the gallbladder wall") == ["hepatobiliary"]
    assert "urinary" not in tag_organs("the gallbladder wall")
    assert tag_organs("bone marrow aspirate") == ["hematologic"]
    assert tag_organs("bone fracture") == ["musculoskeletal"]
    assert tag_organs("an image with no organ words") == []


def test_answer_normalization_and_type():
    assert normalize_answer("  The Liver. ") == "liver"
    assert qa_type("Yes") == "yesno"
    assert qa_type("hepatobiliary") == "open"
