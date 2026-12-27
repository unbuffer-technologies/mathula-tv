from types import SimpleNamespace

from mathula_tv import dub_workbench as wb


def test_the_checking_voice_takes_fewer_steps_and_one_reading(monkeypatch):
    monkeypatch.delenv("MATHULA_CHECK_NUM_STEP", raising=False)
    monkeypatch.delenv("MATHULA_MEASURE_ALL_TAKES", raising=False)
    backend = SimpleNamespace(client=SimpleNamespace(default_generation={"num_step": 64}), measure_all_takes=True)
    wb.check_voice(backend)
    assert backend.client.default_generation == {"num_step": 16} and backend.measure_all_takes is False
    monkeypatch.setenv("MATHULA_CHECK_NUM_STEP", "64")
    wb.check_voice(backend)
    assert backend.client.default_generation == {"num_step": 64}
    wb.check_voice(object())          # a voice with neither is left as it is
