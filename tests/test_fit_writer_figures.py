"""The writer never cuts a figure to make a sentence fit (job 9863fa63: "five thousand" arrests was dropped)."""
from mathula_tv import fit_writer


def test_a_wording_that_drops_a_number_is_found_out():
    old = "Kuboshwe abantu abangu-five thousand abangekho emthethweni."
    assert fit_writer.dropped_figures(old, "Kuboshwe abangekho emthethweni.") == ["five", "thousand"]
    assert fit_writer.dropped_figures(old, "Sekuboshwe abangu-five thousand.") == []
    assert fit_writer.dropped_figures("imali engu-six-point-eight million rand", "u-six-point-eight million") == []
